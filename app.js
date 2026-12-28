import * as ort from "./vendor/ort.wasm.min.mjs";
import { caption, toInput } from "./caption.js";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

const $ = (id) => document.getElementById(id);
const figure = document.querySelector("figure");
const input = $("image");
let busy = false;

const config = await (await fetch("model.json")).json();
const totalMB = Math.round(config.bytes / 1e6);
let loading;

async function download(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url}`);
  const reader = response.body.getReader();
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onBytes(value.length);
  }
  return new Uint8Array(await new Blob(chunks).arrayBuffer());
}

function load() {
  loading ??= (async () => {
    let got = 0;
    const onBytes = (n) => {
      got += n;
      $("status").textContent = `Downloading the model: ${Math.round(got / 1e6)} of ${totalMB} MB`;
    };
    const sessions = {};
    for (const name of ["encoder", "decoder"]) {
      sessions[name] = await ort.InferenceSession.create(await download(`${name}.onnx`, onBytes));
    }
    return sessions;
  })().catch((error) => {
    loading = undefined;
    throw error;
  });
  return loading;
}

async function run(blob) {
  if (busy) return;
  busy = true;
  input.disabled = true;
  try {
    // Ignore colour profiles, as Pillow does, so the model sees the same pixels.
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: "none" });
    if (bitmap.width * bitmap.height > 25_000_000) throw new Error("The image has too many pixels.");
    const canvas = document.createElement("canvas");
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(bitmap, 0, 0);

    URL.revokeObjectURL($("preview").src);
    $("preview").src = URL.createObjectURL(blob);
    $("caption").textContent = "";
    figure.hidden = false;

    const sessions = await load();
    $("status").textContent = "Writing a caption…";
    await new Promise((r) => setTimeout(r, 30));
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    const text = await caption(ort, sessions, config, toInput(pixels, canvas.width, canvas.height));
    $("caption").textContent = text || "The model could not describe this image.";
    $("status").textContent = "";
  } catch (error) {
    console.error(error);
    $("status").textContent = error.message?.startsWith("The image") ? error.message : "Could not caption this image.";
  } finally {
    busy = false;
    input.disabled = false;
  }
}

input.addEventListener("change", () => {
  const file = input.files[0];
  if (!file) return;
  if (!["image/jpeg", "image/png"].includes(file.type) || file.size > 5 * 1024 * 1024) {
    $("status").textContent = "Choose a JPEG or PNG under 5 MB.";
    return;
  }
  run(file);
});

for (const [i, name] of config.samples.entries()) {
  const button = document.createElement("button");
  button.type = "button";
  button.setAttribute("aria-label", `Caption sample ${i + 1}`);
  const image = document.createElement("img");
  image.src = `samples/${name}`;
  image.alt = "";
  button.append(image);
  button.addEventListener("click", async () => run(await (await fetch(image.src)).blob()));
  $("samples").append(button);
}
