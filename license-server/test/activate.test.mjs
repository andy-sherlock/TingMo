import test from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { createHash, generateKeyPairSync, verify } from "node:crypto";
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import worker from "../src/worker.js";

const schema = readFileSync(new URL("../schema.sql", import.meta.url), "utf8");
const device = n => n.toString(16).padStart(64, "0");
const codeHash = createHash("sha256").update("BETA").digest("hex");

function fixture(t) {
  const sql = new DatabaseSync(":memory:");
  t.after(() => sql.close());
  sql.exec(schema);
  sql.prepare("INSERT INTO activation_codes(code_hash, label) VALUES (?, ?)").run(codeHash, "首轮");

  // 测试可在真正执行写语句之前暂停各请求，固定并发交错顺序。
  const db = {
    beforeWrite: null,
    prepare(query) {
      const statement = sql.prepare(query);
      return { bind(...args) {
        return {
          first: async () => statement.get(...args) ?? null,
          async run() {
            if (db.beforeWrite) await db.beforeWrite();
            return { meta: { changes: statement.run(...args).changes } };
          },
        };
      } };
    },
  };

  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const env = { DB: db, ENVIRONMENT: "dev",
    LICENSE_SIGNING_PRIVATE_KEY: privateKey.export({ type: "pkcs8", format: "der" }).toString("base64"),
  };
  function verifiedPayload(license) {
    assert.deepEqual(Object.keys(license).sort(), ["format", "payload_b64", "signature"]);
    assert.equal(license.format, "vsub-license-v1");
    for (const text of [license.payload_b64, license.signature]) {
      assert.match(text, /^[A-Za-z0-9_-]+$/);
      assert.equal(Buffer.from(text, "base64url").toString("base64url"), text);
    }
    const signature = Buffer.from(license.signature, "base64url");
    assert.equal(signature.length, 64);
    assert.ok(verify(null, Buffer.from("vsub-license-v1." + license.payload_b64, "ascii"), publicKey, signature));
    return JSON.parse(Buffer.from(license.payload_b64, "base64url").toString("utf8"));
  }
  async function request(path, method, body) {
    const response = await worker.fetch(new Request("https://test.invalid" + path, {
      method, body, headers: { "Content-Type": "application/json" },
    }), env);
    assert.equal(response.headers.get("content-type"), "application/json; charset=utf-8");
    assert.equal(response.headers.get("cache-control"), "no-store");
    return { status: response.status, data: await response.json() };
  }

  const activate = (n, fields = {}) => request("/v1/activate", "POST", JSON.stringify({
    activation_code: " beta ", device_hash: device(n), ...fields,
  }));
  async function seed(count) {
    for (let n = 1; n <= count; n++) assert.equal((await activate(n)).status, 200);
  }
  function pauseUntilWritersReady(count) {
    let release;
    const ready = new Promise(resolve => { release = resolve; });
    db.beforeWrite = () => {
      if (--count === 0) {
        db.beforeWrite = null;
        release();
      }
      return ready;
    };
  }
  const count = () => sql.prepare("SELECT COUNT(*) AS n FROM device_activations").get().n;
  return { sql, db, env, verifiedPayload, request, activate, seed, count, pauseUntilWritersReady };
}

test("健康检查、路由和输入校验", async t => {
  const { request, activate, count } = fixture(t);
  assert.deepEqual(await request("/health", "GET"), {
    status: 200, data: { ok: true, service: "video-subber-license", env: "dev" },
  });
  assert.equal((await request("/other", "GET")).status, 404);
  assert.equal((await request("/v1/activate", "GET")).status, 405);
  assert.equal((await request("/health", "POST")).status, 405);
  for (const raw of ["{", "null", "{}", '{"device_hash":"' + device(1) + '"}', '{"activation_code":"BETA"}']) {
    assert.equal((await request("/v1/activate", "POST", raw)).status, 400);
  }
  for (const value of ["a".repeat(63), "A".repeat(64), "z".repeat(64), device(1) + "\n", [device(1)]]) {
    assert.equal((await activate(1, { device_hash: value })).status, 400);
  }
  for (const value of ["   ", "abc", "a".repeat(129), 1234]) {
    assert.equal((await activate(1, { activation_code: value })).status, 400);
  }
  assert.equal((await activate(1, { app_version: 123 })).status, 400);
  assert.equal(count(), 0);
});

test("无效码及已停用码", async t => {
  const { sql, activate, seed } = fixture(t);
  assert.deepEqual(await activate(1, { activation_code: "nope" }), {
    status: 404, data: { error: "invalid_code" },
  });
  await seed(1);
  sql.exec("UPDATE activation_codes SET status = 'disabled'");
  for (const n of [1, 2]) {
    assert.deepEqual(await activate(n), { status: 403, data: { error: "code_disabled" } });
  }
});

test("首次激活写入一个名额并返回凭据", async t => {
  const { sql, activate, count, verifiedPayload } = fixture(t);
  const { status, data } = await activate(1);
  assert.equal(status, 200);
  assert.equal(count(), 1);
  const row = sql.prepare("SELECT * FROM device_activations").get();
  assert.equal(row.app_version, "");
  assert.equal(new Date(row.activated_at).toISOString(), row.activated_at);
  const payload = verifiedPayload(data.license);
  assert.deepEqual({ ...data, license: payload }, {
    ok: true, already_activated: false,
    license: {
      version: 1, product: "video-subber", code_label: "首轮", device_hash: device(1),
      activated_at: row.activated_at, issued_at: new Date(payload.issued_at).toISOString(),
    },
  });
});

test("同机重试五次，保留首次时间并更新版本和最近时间", async t => {
  const { sql, activate, count, verifiedPayload } = fixture(t);
  const first = await activate(1);
  sql.exec("UPDATE device_activations SET last_activated_at = '2000-01-01T00:00:00.000Z'");
  for (let i = 0; i < 5; i++) {
    const { status, data } = await activate(1, { app_version: "版".repeat(40) });
    assert.equal(status, 200);
    assert.equal(data.already_activated, true);
    assert.equal(verifiedPayload(data.license).activated_at, verifiedPayload(first.data.license).activated_at);
  }
  const row = sql.prepare("SELECT * FROM device_activations").get();
  assert.equal(row.app_version, "版".repeat(32));
  assert.ok(row.last_activated_at >= row.activated_at);
  assert.equal(count(), 1);
});

test("30 台不同设备并发抢最后一位", async t => {
  const { seed, activate, count, pauseUntilWritersReady } = fixture(t);
  await seed(9);
  pauseUntilWritersReady(30);
  const results = await Promise.all(Array.from({ length: 30 }, (_, i) => activate(10 + i)));
  assert.equal(results.filter(r => r.status === 200 && r.data.already_activated === false).length, 1);
  const full = results.filter(r => r.status === 409);
  assert.equal(full.length, 29);
  for (const r of full) assert.deepEqual(r.data, { error: "quota_full", message: "本轮内测名额已满。" });
  assert.equal(count(), 10);
});

test("同设备十次并发争最后一位", async t => {
  const { seed, activate, count, pauseUntilWritersReady } = fixture(t);
  await seed(9);
  pauseUntilWritersReady(10);
  const results = await Promise.all(Array.from({ length: 10 }, () => activate(10)));
  assert.ok(results.every(r => r.status === 200));
  assert.equal(results.filter(r => r.data.already_activated === false).length, 1);
  assert.equal(results.filter(r => r.data.already_activated === true).length, 9);
  assert.equal(count(), 10);
});

test("满额拦新设备，老设备继续激活", async t => {
  const { seed, activate, count } = fixture(t);
  await seed(10);
  assert.equal((await activate(11)).status, 409);
  const old = await activate(1);
  assert.equal(old.status, 200);
  assert.equal(old.data.already_activated, true);
  assert.equal(count(), 10);
});

test("上限从 10 调到 50 后立即放行", async t => {
  const { sql, seed, activate, count } = fixture(t);
  await seed(10);
  assert.equal((await activate(11)).status, 409);
  sql.exec("UPDATE activation_codes SET max_devices = 50");
  assert.equal((await activate(11)).status, 200);
  assert.equal(count(), 11);
});

test("新设备查码后、写入前停用，复查返回停用", async t => {
  const { sql, db, activate, count } = fixture(t);
  db.beforeWrite = () => sql.exec("UPDATE activation_codes SET status = 'disabled'");
  assert.deepEqual(await activate(1), { status: 403, data: { error: "code_disabled" } });
  assert.equal(count(), 0);
});

test("制码工具输出可执行 SQL，含引号的标签可原样保存", async t => {
  const { sql, activate, verifiedPayload } = fixture(t);
  const script = fileURLToPath(new URL("../scripts/hash-code.mjs", import.meta.url));
  const label = "O'Brien'); DROP TABLE activation_codes; --";
  const output = execFileSync(process.execPath, [script, " Another-Code ", label, "50"], { encoding: "utf8" });
  assert.doesNotMatch(output, /another-code/i);
  sql.exec(output);
  const result = await activate(1, { activation_code: "another-code" });
  assert.equal(result.status, 200);
  assert.equal(verifiedPayload(result.data.license).code_label, label);
  assert.equal(sql.prepare("SELECT max_devices FROM activation_codes WHERE label = ?").get(label).max_devices, 50);
});

for (const [name, value] of [["缺失", undefined], ["损坏", "!!!!"], ["无效 DER", "YWJj"]]) {
  test(`签名私钥${name}时拒绝激活，设备表仍为空`, async t => {
    const { activate, env, count } = fixture(t);
    env.LICENSE_SIGNING_PRIVATE_KEY = value;
    assert.deepEqual(await activate(1), { status: 500, data: { error: "signing_not_configured" } });
    assert.equal(count(), 0);
  });
}
