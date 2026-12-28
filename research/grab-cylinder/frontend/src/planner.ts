import { api, consoleMode } from "./api"
import { $ } from "./dom"
import {
  liveRefresh,
  measuredScene,
  openForces,
  openRun,
  pointPanel,
  receivePlan,
  rigPage,
  showTrial,
  WorkspaceWindow,
} from "./experiment/experiment"
import { sideName } from "./ui"
import { app, params } from "./session"
import { setupMachines, testInitialMachines } from "./simulation/machines"
import { algorithm, algorithms, tab } from "./simulation/planning"
import { defaults, initialRefresh, saved, switchSource } from "./simulation/scene"
import { task } from "./tasks"

if (params.has("profile")) {
  pointPanel(true)
  await task("Opening simulated actuation profile…", async () => {
    const data = await api("profile-demo", { id: params.get("profile") })
    measuredScene(data.scene)
    showTrial(data)
    openForces()
  })
} else if (params.has("recording")) {
  const id = params.get("recording")
  pointPanel(true)
  for (const key of [
    "tabs",
    "custom",
    "refresh",
    "twin",
    "routes",
    "operate",
    "videoSwitch",
    "devices",
    "history",
  ])
    $(key).hidden = true
  document.querySelector("h1").textContent = "Recording"
  $("mode").textContent = "Replay"
  $("pointPanel").setAttribute("aria-label", "Recording data")
  $("pointPanel").querySelector("h2").textContent = "Twin prediction"
  $("past").querySelector("h2").textContent = "Measured data"
  await task("Loading recording…", async () => {
    const row = consoleMode.recordings.find((r) => r.id === id)
    if (!row) throw Error("Recording unavailable.")
    document.title = sideName(row.side) + " · " + new Date(row.wall_ms).toLocaleString() + " · SpiRob"
    await openRun(id)
    $("returnLive").hidden = true
    $("comparison").querySelector("details").open = true
  })
} else if (rigPage) {
  setupMachines()
  tab("experiment")
  pointPanel(true)
  const rigWindow: WorkspaceWindow = window
  rigWindow.receivePlan = receivePlan
  const selection = document.referrer.startsWith(location.origin + "/")
    ? (window.opener as WorkspaceWindow)?.takePlan?.(window)
    : null
  if (selection) receivePlan(selection)
  else liveRefresh()
  void testInitialMachines()
} else {
  $("custom").disabled = $("refresh").disabled = true
  setupMachines()
  const guided = params.has("guided") || params.has("guided_cem")
  if (guided && algorithms.guided_cem) algorithm.value = "guided_cem"
  if (params.has("custom")) {
    if (guided) {
      switchSource(true, { ...defaults, center: [0, -56, -110], elevation: 90 })
      tab("goal")
    } else
      switchSource(
        true,
        params.has("upright") ? { ...defaults, center: [0, 90, -140], elevation: 90 } : null,
      )
  } else if (saved.on && !app.hasLab) switchSource(true)
  else {
    initialRefresh()
  }
}
