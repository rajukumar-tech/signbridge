export const validLabel = (label) => /^[a-z0-9][a-z0-9_-]{0,49}$/.test(label) && !["constructor", "prototype", "__proto__"].includes(label);

export function validateDataset(raw) {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new Error("Invalid dataset");
  const entries = Object.entries(raw);
  if (entries.length > 100) throw new Error("Too many labels");
  const result = Object.create(null);
  const finite = (v) => typeof v === "number" && Number.isFinite(v);
  for (const [label, entry] of entries) {
    if (!validLabel(label) || !entry || !Array.isArray(entry.windows) || !Array.isArray(entry.clips) ||
        entry.windows.length > 1000 || entry.clips.length > 3 ||
        !entry.windows.every(w => Array.isArray(w) && w.length === 630 && w.every(finite)) ||
        !entry.clips.every(c => Array.isArray(c) && c.length <= 600 && c.every(frame =>
          Array.isArray(frame) && frame.length === 2 && frame.every(hand =>
            hand === null || (Array.isArray(hand) && hand.length === 21 && hand.every(p =>
              Array.isArray(p) && p.length === 3 && p.every(finite))))))) throw new Error("Invalid dataset entry");
    result[label] = { windows: entry.windows, clips: entry.clips };
  }
  return result;
}
