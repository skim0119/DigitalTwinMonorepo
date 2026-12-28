import { $ } from "./dom"

export const buttons = (id: string) => [...$(id).querySelectorAll("button")]
export const signed = (n: number) => (n > 0 ? "+" : "") + Math.round(n)
export const errorMessage = (err: unknown) => (err instanceof Error ? err.message : String(err))
export const status = (id: string, msg: string) => {
  $(id).textContent = msg
  $(id).hidden = !msg
}

const sides: Record<string, string> = { top: "Top", bottom: "Bottom", left: "Left", right: "Right" }
export const sideName = (side: string) => sides[side] || "Attempt"
