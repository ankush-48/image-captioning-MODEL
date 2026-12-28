// Preprocessing and beam search, matching captioner/model.py and captioner/decode.py.
const SIZE = 224;

// The same nearest-neighbour resize Pillow uses, then pixels / 255.
export function toInput(rgba, width, height, channels = 4) {
  const out = new Float32Array(SIZE * SIZE * 3);
  for (let y = 0; y < SIZE; y++) {
    const sy = Math.min(height - 1, Math.floor(((y + 0.5) * height) / SIZE));
    for (let x = 0; x < SIZE; x++) {
      const sx = Math.min(width - 1, Math.floor(((x + 0.5) * width) / SIZE));
      const from = (sy * width + sx) * channels;
      const to = (y * SIZE + x) * 3;
      for (let c = 0; c < 3; c++) out[to + c] = rgba[from + c] / 255;
    }
  }
  return out;
}

function pad(ids, length, side) {
  const kept = ids.slice(-length);
  const zeros = new Array(length - kept.length).fill(0);
  return side === "pre" ? zeros.concat(kept) : kept.concat(zeros);
}

function topIndices(row, count) {
  const best = [];
  for (let i = 0; i < row.length; i++) {
    if (best.length === count && row[i] <= row[best[count - 1]]) continue;
    let at = best.length;
    while (at > 0 && row[i] > row[best[at - 1]]) at--;
    best.splice(at, 0, i);
    if (best.length > count) best.pop();
  }
  return best;
}

async function beamSearch(predict, config, alpha = 0.7) {
  const { words, maxLength, padding, beamWidth } = config;
  const start = words.indexOf("startseq");
  const end = words.indexOf("endseq");
  let beams = [{ ids: [start], logp: 0 }];
  const finished = [];
  const score = (b) => b.logp / Math.max(b.ids.length - 1, 1) ** alpha;

  for (let step = 0; step < maxLength; step++) {
    const rows = await predict(beams.map((b) => pad(b.ids, maxLength, padding)));
    const candidates = [];
    beams.forEach((beam, i) => {
      for (const token of topIndices(rows[i], beamWidth + 2)) {
        const word = words[token];
        if (word == null || word === "<unk>" || word === "startseq" || token === beam.ids[beam.ids.length - 1]) continue;
        candidates.push({ ids: [...beam.ids, token], logp: beam.logp + Math.log(rows[i][token] + 1e-12) });
      }
    });
    candidates.sort((a, b) => b.logp - a.logp);
    beams = [];
    for (const c of candidates.slice(0, beamWidth)) {
      (c.ids[c.ids.length - 1] === end ? finished : beams).push(c);
    }
    if (!beams.length || finished.length >= beamWidth) break;
  }

  const pool = finished.length ? finished : beams;
  if (!pool.length) return "";
  const best = pool.reduce((a, b) => (score(b) > score(a) ? b : a));
  return best.ids.filter((i) => i !== start && i !== end).map((i) => words[i]).join(" ");
}

export async function caption(ort, sessions, config, input) {
  const image = new ort.Tensor("float32", input, [1, SIZE, SIZE, 3]);
  const encoded = await sessions.encoder.run({ image });
  const features = encoded[sessions.encoder.outputNames[0]].data;
  const TokenArray = config.tokenType === "int32" ? Int32Array : Float32Array;

  return beamSearch(async (sequences) => {
    const n = sequences.length;
    const repeated = new Float32Array(n * features.length);
    for (let i = 0; i < n; i++) repeated.set(features, i * features.length);
    const tokens = TokenArray.from(sequences.flat());
    const result = await sessions.decoder.run({
      features: new ort.Tensor("float32", repeated, [n, features.length]),
      tokens: new ort.Tensor(config.tokenType, tokens, [n, config.maxLength]),
    });
    const out = result[sessions.decoder.outputNames[0]];
    const size = out.dims[1];
    return Array.from({ length: n }, (_, i) => out.data.subarray(i * size, (i + 1) * size));
  }, config);
}
