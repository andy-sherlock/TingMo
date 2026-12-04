export function normalizeCode(value) {
  if (typeof value !== "string") return "";
  const code = value.trim().toUpperCase();
  return code.length >= 4 && code.length <= 128 ? code : "";
}

export async function hashCode(normalizedCode) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(normalizedCode));
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
}

export function buildLicensePayload(label, deviceHash, activatedAt, issuedAt) {
  // 听墨客户端会校验已签名的 product 字段，已有激活凭证使用同一固定代号。
  return {
    version: 1, product: "video-subber", code_label: label, device_hash: deviceHash,
    activated_at: activatedAt, issued_at: issuedAt,
  };
}

const format = "vsub-license-v1";
const utf8 = new TextEncoder();

function base64url(bytes) {
  return btoa(Array.from(bytes, byte => String.fromCharCode(byte)).join(""))
    .replaceAll("+", "-").replaceAll("/", "_").replace(/=+$/, "");
}

async function importSigningKey(privateKeyB64) {
  const der = atob(privateKeyB64);
  if (!der || btoa(der) !== privateKeyB64) throw new Error("Invalid private key encoding");
  return crypto.subtle.importKey("pkcs8", Uint8Array.from(der, c => c.charCodeAt(0)),
    "Ed25519", false, ["sign"]);
}

async function signWithKey(payload, key) {
  const payload_b64 = base64url(utf8.encode(JSON.stringify(payload)));
  const signature = await crypto.subtle.sign("Ed25519", key, utf8.encode(format + "." + payload_b64));
  return { format, payload_b64, signature: base64url(new Uint8Array(signature)) };
}

export async function signLicensePayload(payload, privateKeyB64) {
  return signWithKey(payload, await importSigningKey(privateKeyB64));
}

function json(status, data) {
  return Response.json(data, { status, headers: {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
  } });
}

async function activate(request, { DB: db, LICENSE_SIGNING_PRIVATE_KEY }) {
  const input = await request.json().catch(() => null);
  const code = normalizeCode(input?.activation_code);
  const device = input?.device_hash;
  const version = input?.app_version;
  if (!code || typeof device !== "string" || !/^[a-f0-9]{64}$/.test(device)
      || (version !== undefined && typeof version !== "string")) {
    return json(400, { error: "invalid_request" });
  }
  const appVersion = Array.from(version ?? "").slice(0, 32).join("");
  const entry = await db.prepare("SELECT id, label, status FROM activation_codes WHERE code_hash = ?")
    .bind(await hashCode(code)).first();
  if (!entry) return json(404, { error: "invalid_code" });
  if (entry.status !== "active") return json(403, { error: "code_disabled" });

  // 数据库生成首次激活时间。先验证私钥，再写库，最后用数据库里的时间签发。
  let signingKey;
  try {
    signingKey = await importSigningKey(LICENSE_SIGNING_PRIVATE_KEY);
  } catch {
    return json(500, { error: "signing_not_configured" });
  }

  const lookup = db.prepare(
    "SELECT activated_at FROM device_activations WHERE activation_code_id = ? AND device_hash = ?"
  ).bind(entry.id, device);

  async function success(deviceRow, alreadyActivated) {
    const payload = buildLicensePayload(entry.label, device, deviceRow.activated_at, new Date().toISOString());
    const license = await signWithKey(payload, signingKey);
    if (alreadyActivated) {
      await db.prepare(`UPDATE device_activations
        SET last_activated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), app_version = ?
        WHERE activation_code_id = ? AND device_hash = ?`).bind(appVersion, entry.id, device).run();
    }
    return json(200, {
      ok: true, already_activated: alreadyActivated,
      license,
    });
  }

  const existing = await lookup.first();
  if (existing) return success(existing, true);

  const result = await db.prepare(`INSERT OR IGNORE INTO device_activations
      (activation_code_id, device_hash, app_version)
    SELECT id, ?, ? FROM activation_codes
    WHERE id = ? AND status = 'active'
      AND (SELECT COUNT(*) FROM device_activations WHERE activation_code_id = ?) < max_devices`)
    .bind(device, appVersion, entry.id, entry.id).run();
  const registered = await lookup.first();
  if (registered) return success(registered, result.meta.changes === 0);

  const current = await db.prepare("SELECT status FROM activation_codes WHERE id = ?").bind(entry.id).first();
  if (!current) return json(404, { error: "invalid_code" });
  if (current.status !== "active") return json(403, { error: "code_disabled" });
  return json(409, { error: "quota_full", message: "本轮内测名额已满。" });
}

export async function handleRequest(request, env) {
  const path = new URL(request.url).pathname;
  if (path === "/health" && request.method === "GET") {
    return json(200, { ok: true, service: "video-subber-license", env: env.ENVIRONMENT || "unknown" });
  }
  if (path === "/v1/activate" && request.method === "POST") {
    try {
      return await activate(request, env);
    } catch {
      return json(500, { error: "internal_error" });
    }
  }
  if (path === "/health" || path === "/v1/activate") return json(405, { error: "method_not_allowed" });
  return json(404, { error: "not_found" });
}

export default { fetch: handleRequest };
