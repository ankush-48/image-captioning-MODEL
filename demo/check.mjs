// Runs the browser's captioning code on the exported models and compares with Python.
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-web";
import { caption, toInput } from "./web/caption.js";

const [site, parity] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;
const config = JSON.parse(readFileSync(`${site}/model.json`, "utf8"));
const expected = JSON.parse(readFileSync(`${parity}/expected.json`, "utf8"));
const sessions = {
  encoder: await ort.InferenceSession.create(readFileSync(`${site}/encoder.onnx`)),
  decoder: await ort.InferenceSession.create(readFileSync(`${site}/decoder.onnx`)),
};

let failed = 0;
for (const [name, want] of Object.entries(expected)) {
  const pixels = readFileSync(`${parity}/${name}.rgb`);
  const got = await caption(ort, sessions, config, toInput(pixels, 224, 224, 3));
  console.log(`::notice title=browser ${name}::${got}`);
  if (got !== want) {
    failed++;
    console.log(`::error title=${name}::expected "${want}", got "${got}"`);
  }
}
process.exit(failed ? 1 : 0);
