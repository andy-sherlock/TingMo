import { hashCode, normalizeCode } from "../src/worker.js";

const [rawCode, label, limit, ...extra] = process.argv.slice(2);
const code = normalizeCode(rawCode);
if (!code || label === undefined || !/^[1-9][0-9]*$/.test(limit) ||
    !Number.isSafeInteger(Number(limit)) || extra.length) {
  console.error("用法：node scripts/hash-code.mjs <4～128字符激活码> <标签> <正整数设备上限>");
  process.exit(1);
}

const hash = await hashCode(code);
console.log(`-- code_hash: ${hash}`);
console.log(`INSERT INTO activation_codes (code_hash, label, max_devices) VALUES ('${hash}', '${label.replaceAll("'", "''")}', ${Number(limit)});`);
