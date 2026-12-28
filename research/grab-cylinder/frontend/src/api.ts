import { app } from "./session"
import { PlannerInfo } from "./types"

// A single host handles MPC. Planning may use the entire selected pool.
export const pool = {
  primary: null as string | null,
  selected: null as string | string[] | null,
  discovery: null as Promise<void> | null,
}
export async function api(path: string, fields: Record<string, unknown> = {}) {
  const simulate =
    app.hasLab &&
    !app.experimentOpen &&
    ["plan", "edit-path", "refresh", "custom", "refine", "mpc", "progress"].includes(path)
  const response = await fetch((simulate ? "/simulation/" : "/") + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      revision: app.scene?.revision,
      session: app.result?.session,
      server: ["plan", "refine", "simulation/refine"].includes(path)
        ? pool.selected
        : path === "mpc"
          ? pool.primary
          : undefined,
      ...fields,
    }),
  })
  const body = await response.json()
  if (!response.ok) throw Error(body.error)
  return body
}

export const consoleMode: PlannerInfo = await api("info")
app.hasLab = !!consoleMode.point
