import { api, pool } from "../api"
import { $ } from "../dom"
import { withProgress } from "../progress"
import { app } from "../session"
import { lock } from "../tasks"
import { errorMessage } from "../ui"

type Machine = {
  toggle: HTMLInputElement
  address: HTMLInputElement
  host: string | null
  gpus: number
  saved: string
  test: (initial?: boolean) => Promise<void>
}
const machines: Machine[] = []
let probes = 0
const maxMachines = 8
const local = $("localTwin")
export function searchServers() {
  const selected = machines.filter((m) => m.toggle.checked).map((m) => m.host)
  if (local.checked) selected.push(null)
  return selected.length > 1 ? selected : pool.primary
}
function updateSearchPool() {
  const active = machines.filter((m) => m.toggle.checked)
  if (!active.length) local.checked = true
  pool.primary = active[0]?.host || null
  pool.selected = searchServers()
  const count = active.length + Number(local.checked),
    name = pool.primary || "Local"
  local.disabled = !active.length || (!local.checked && count >= maxMachines)
  for (const m of machines) m.toggle.disabled = !m.host || (!m.toggle.checked && count >= maxMachines)
  $("twin").title = "Digital twin · " + name + (count > 1 ? " + " + (count - 1) : "")
  $("twinName").textContent = name + (count > 1 ? " + " + (count - 1) : "")
  if (probes && !active.length) $("twinName").textContent = "Checking machines…"
  $("twin").setAttribute("aria-label", $("twin").title)
  const gpus = active.reduce((total, m) => total + m.gpus, 0)
  const devices = gpus ? " · " + gpus + (gpus === 1 ? " GPU" : " GPUs") : ""
  $("searchSummary").textContent = (count === 1 ? "1 machine" : count + " machines") + devices
}
function saveHosts() {
  try {
    localStorage.setItem("grasp.hosts", JSON.stringify(machines.map((m) => m.saved).filter(Boolean)))
  } catch {}
}
function addMachine(value = "") {
  const row = $("machineRow").content.firstElementChild.cloneNode(true) as HTMLFormElement
  const [toggle, address] = row.querySelectorAll("input")
  const lamp = row.querySelector<HTMLElement>(".lamp"),
    note = row.querySelector("small")
  const m: Machine = {
    toggle,
    address,
    host: null,
    gpus: 0,
    saved: value,
    test: null,
  }
  machines.push(m)
  function light(state: string, label: string, error = "") {
    lamp.dataset.state = state
    lamp.title = label
    lamp.setAttribute("aria-label", label)
    toggle.setAttribute("aria-label", "Use " + (address.value || "machine"))
    note.textContent = error
    note.hidden = !error
  }
  address.value = value
  light("idle", "Untested")
  toggle.onchange = updateSearchPool
  address.oninput = () => {
    m.host = null
    toggle.checked = false
    light("idle", "Untested")
    updateSearchPool()
  }
  row.querySelector<HTMLButtonElement>("button[type=button]").onclick = () => {
    machines.splice(machines.indexOf(m), 1)
    row.remove()
    saveHosts()
    updateSearchPool()
  }
  m.test = async (initial = false) => {
    if (!initial && (app.probing || app.busy || app.updating)) return
    const host = address.value.trim().toLowerCase()
    if (machines.some((other) => other !== m && other.address.value.trim().toLowerCase() === host)) {
      light("failed", "Duplicate", "This machine already has a row.")
      return
    }
    probes++
    app.probing = true
    if (!initial) lock(true)
    $("machineList").inert = true
    light("testing", "Testing")
    const button = row.querySelector("button")
    button.textContent = "Testing…"
    try {
      const probe = initial
        ? await api("twin", { server: host })
        : await withProgress("twin", { server: host })
      m.gpus = probe.gpus ?? 0
      m.host = m.saved = host
      saveHosts()
      light("ready", m.gpus ? "Ready · " + m.gpus + (m.gpus === 1 ? " GPU" : " GPUs") : "Ready")
      if (initial && machines.filter((other) => other.toggle.checked).length < maxMachines) {
        toggle.checked = true
        local.checked = false
      }
    } catch (err) {
      m.host = null
      toggle.checked = false
      light("failed", "Test failed", errorMessage(err))
    } finally {
      button.textContent = "Test"
      probes--
      app.probing = probes > 0
      $("machineList").inert = app.probing
      updateSearchPool()
      if (!initial) lock(false)
    }
  }
  row.onsubmit = (e) => {
    e.preventDefault()
    m.test()
  }
  $("searchHosts").append(row)
  return m
}
local.onchange = updateSearchPool
$("addTwin").onclick = () => addMachine().address.focus()
export function setupMachines() {
  const hosts = new Set(["kole", "gulam"])
  try {
    for (const host of new Set(JSON.parse(localStorage.getItem("grasp.hosts") || "[]"))) {
      if (typeof host === "string" && host.trim()) hosts.add(host.trim().toLowerCase())
    }
  } catch {}
  for (const host of hosts) addMachine(host)
  // Discovery must also run when mocap is unavailable or the scene is saved.
  pool.discovery = Promise.all(machines.map(machine => machine.test(true))).then(() => {
    pool.discovery = null
  })
  updateSearchPool()
}
