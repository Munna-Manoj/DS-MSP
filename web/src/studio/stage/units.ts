// Lengths in a result are in the unit of the board's square size. A result made in Studio
// records that unit (the config's length_unit); for one that does not, the user says once which
// unit it was. Lengths are then shown in millimetres or metres.
import { useSyncExternalStore } from "react";

export type Unit = "m" | "cm" | "mm" | "?";
const KEY = "dsmsp.unit";
const TO_MM: Record<Unit, number | null> = { m: 1000, cm: 10, mm: 1, "?": null };

// One choice for the whole page: every view that shows a length reads the same unit, and a
// change made in one view (the 3D panel, say) redraws the others (the pair table).
let chosen: Unit | null = null;
const listeners = new Set<() => void>();

export function currentUnit(): Unit {
  if (chosen == null) {
    try {
      const v = window.localStorage.getItem(KEY);
      chosen = v === "m" || v === "cm" || v === "mm" ? v : "?";
    } catch {
      chosen = "?";
    }
  }
  return chosen;
}

function known(v: unknown): v is "m" | "cm" | "mm" {
  return v === "m" || v === "cm" || v === "mm";
}

/** The unit a result records for its square size (its report, else its resolved config), or
 *  null when it records none (older results, or a config without length_unit). */
export function recordedUnit(doc: {
  report?: { length_unit?: unknown } | null;
  manifest?: { configuration?: { resolved?: Record<string, unknown> } } | null;
} | null | undefined): Unit | null {
  const v = doc?.report?.length_unit ?? doc?.manifest?.configuration?.resolved?.length_unit;
  return known(v) ? v : null;
}

/** Show lengths in the unit a result records, without saving it as this browser's choice;
 *  null goes back to the unit chosen in this browser. */
export function showRecordedUnit(u: Unit | null): void {
  chosen = u;
  listeners.forEach((f) => f());
}

export function chooseUnit(u: Unit): void {
  chosen = u;
  try {
    window.localStorage.setItem(KEY, u);
  } catch {
    /* private window: the choice lasts for this page only */
  }
  listeners.forEach((f) => f());
}

function subscribe(f: () => void): () => void {
  listeners.add(f);
  return () => { listeners.delete(f); };
}

export function useUnit(): [Unit, (u: Unit) => void] {
  return [useSyncExternalStore(subscribe, currentUnit), chooseUnit];
}

/** What a list of lengths says about their unit: nothing once the unit is known (each length
 *  names its own), else where the lengths come from and where to say the unit. */
export function unitNote(unit: Unit): string | null {
  return unit === "?" ? "Lengths are in the unit of the board's square size; say which unit that was above the 3D view to see millimetres." : null;
}

function digits(v: number): number {
  const a = Math.abs(v);
  return a >= 100 ? 0 : a >= 10 ? 1 : a >= 0.1 ? 2 : 3;
}

/** A length for reading: "1.24 mm", "2.50 m", or "0.0012 units" when the unit is not known. */
export function length(v: number | null | undefined, unit: Unit): string {
  if (v == null || !Number.isFinite(v)) return "—";
  const k = TO_MM[unit];
  if (k == null) return `${v.toFixed(Math.abs(v) >= 10 ? 2 : 4)} units`;
  const mm = v * k;
  if (Math.abs(mm) >= 1000) return `${(mm / 1000).toFixed(digits(mm / 1000))} m`;
  if (Math.abs(mm) < 0.01 && mm !== 0) return `${(mm * 1000).toFixed(digits(mm * 1000))} µm`;
  return `${mm.toFixed(digits(mm))} mm`;
}

/** Scene units in one millimetre, or null when the unit is not known. */
export function oneMillimetre(unit: Unit): number | null {
  const k = TO_MM[unit];
  return k == null ? null : 1 / k;
}

export const UNIT_CHOICES: { id: Unit; label: string }[] = [
  { id: "?", label: "not sure" },
  { id: "m", label: "metres" },
  { id: "cm", label: "centimetres" },
  { id: "mm", label: "millimetres" },
];
