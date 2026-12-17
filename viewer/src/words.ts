import { formatValue } from "./replay";

// FireRed records eight badge flags, bit 0 first: Boulder (Brock), then Cascade, Thunder,
// Rainbow, Soul, Marsh, Volcano, Earth. Same order as environments/pokemon_firered/symbols.py.
const BADGE_NAMES = ["Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth"];

// Named flags the adapter stores under progress.events (symbols.SNAPSHOT_EVENTS).
const EVENT_PHRASES: Record<string, [string, string]> = {
  got_starter: ["got the starter", "does not have the starter"],
  parcel_delivered: ["delivered the parcel", "has not delivered the parcel"],
  got_ss_ticket: ["got the S.S. Ticket", "does not have the S.S. Ticket"],
  got_hm_cut: ["got HM01 Cut", "does not have HM01 Cut"],
};

function isBoolList(value: unknown): value is boolean[] {
  return Array.isArray(value) && value.every((item) => typeof item === "boolean");
}

function isBoolRecord(value: unknown): value is Record<string, boolean> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  return Object.values(value).every((item) => typeof item === "boolean");
}

function badgeWords(value: unknown): string | null {
  let flags: boolean[] | null = null;
  if (isBoolList(value)) flags = value;
  else if (typeof value === "number" && Number.isInteger(value) && value >= 0) {
    flags = Array.from({ length: BADGE_NAMES.length }, (_, index) => ((value >> index) & 1) === 1);
  }
  if (!flags) return null;
  const earned = flags.flatMap((on, index) => (on ? [BADGE_NAMES[index] ?? `badge ${index + 1}`] : []));
  return earned.length > 0 ? earned.join(", ") : "none";
}

function eventPhrase(name: string, on: boolean): string {
  const known = EVENT_PHRASES[name];
  if (known) return on ? known[0] : known[1];
  const words = name.replace(/_/g, " ");
  return on ? words : `not ${words}`;
}

function eventWords(value: unknown): string | null {
  if (!isBoolRecord(value)) return null;
  const parts = Object.entries(value).map(([name, on]) => eventPhrase(name, on));
  return parts.length > 0 ? parts.join("\n") : "none";
}

function plain(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "string" || typeof value === "boolean" || typeof value === "number") return String(value);
  if (Array.isArray(value) && value.every((item) => item === null || ["string", "boolean", "number"].includes(typeof item))) {
    return value.map((item) => (item === null ? "null" : String(item))).join(", ");
  }
  return formatValue(value);
}

/** Progress values as words. Badges and event flags are not dumped as JSON. */
export function formatProgress(key: string, value: unknown): string {
  if (key === "badges") {
    const text = badgeWords(value);
    if (text !== null) return text;
  }
  if (key === "events") {
    const text = eventWords(value);
    if (text !== null) return text;
  }
  if (isBoolRecord(value)) {
    const text = eventWords(value);
    if (text !== null) return text;
  }
  return plain(value);
}

export function progressLabel(key: string): string {
  return key.replace(/_/g, " ");
}
