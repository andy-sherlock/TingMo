import { webcrypto } from "node:crypto";

const { subtle } = webcrypto;
const { privateKey, publicKey } = await subtle.generateKey("Ed25519", true, ["sign", "verify"]);
const exportBase64 = async (format, key) =>
  Buffer.from(await subtle.exportKey(format, key)).toString("base64");

console.log("服务端私钥（仅在 Wrangler 提示时粘贴，勿保存到仓库）");
console.log(await exportBase64("pkcs8", privateKey));
console.log("客户端公钥");
console.log(await exportBase64("raw", publicKey));
console.log("在 license-server 目录运行 wrangler secret put LICENSE_SIGNING_PRIVATE_KEY --env dev");
console.log("正式环境单独生成密钥，使用 --env prod。");
