import { post } from "../../../../experiment/frontend/api"
import { button, Draft, editor, el, input, Limits, plot, Profile, select } from "./editor"
import { Frames, Geometry, viewer } from "./viewer"
import { PoseQuality, qualityPanel } from "./quality"

type Recording = {
  session: string, name: string, time: string, profile: Profile, status: string, samples?: number,
  poseQuality?: PoseQuality, final?: number[][], archive: string, error?: string,
  videoIssues?: string[], mocapError?: string,
}
type Library = { workspace: string, defaultWorkspace: string, recordings: Recording[], bins: number, skipped: number }
type Info = Library & Geometry & { live: boolean, limits: Limits, fits: Record<string, string>,
  cases: Record<string, {group: string, seconds: number, peak: number}> }
type Start = {
  revision: string, bodies: Record<string, string>,
  rest: { source: string, warning?: string, error?: number, markers: Record<string, number[]> }
}
type Candidate = Draft & {
  novelty?: number, frames?: Frames, error?: string, pending?: boolean, version: number, from?: string,
}
type Poll = { phase: string, elapsed: number, done?: boolean, error?: string, result?: Recording,
  batch?: { total: number, completed: number, cap?: number, case?: string, recorded_s: number,
    missing?: Record<string, number | null> } }

const message = (value: unknown = "") => {
  const box = el("message")
  box.textContent = value instanceof Error ? value.message : String(value)
  box.hidden = !value
}
const stopUI = (busy: boolean) => {
  for (const node of document.querySelectorAll<HTMLElement>("header,main,#records")) node.inert = busy
}
const nameOf = (i: number) => String(i + 1).padStart(2, "0")
const duration = (c: Candidate) => c.profile.ticks.at(-1)!

async function main() {
  stopUI(true)
  const info = await post<Info>("/info")
  async function encodingStatus() {
    const line = el("encoding")
    try {
      const q = await post<{pending: number, completed: number, failed: number, error?: string}>("/encoding")
      line.hidden = !(q.pending || q.completed || q.failed)
      line.classList.toggle("failed", !!q.failed)
      line.textContent = "Video · " + q.pending + " pending · " + q.completed + " completed · " +
        q.failed + " failed" + (q.pending ? " · Keep storage connected" : "") +
        (q.error ? " · " + q.error : "")
    } catch {
      line.hidden = false
      line.textContent = "Video queue unavailable. Check the server before disconnecting storage."
    }
    window.setTimeout(encodingStatus, 2000)
  }
  if (info.live) void encodingStatus()
  const rate = info.limits.rate
  const maxTendon = select("maxTendon")
  for (let kgf = .5; kgf <= info.limits.peak; kgf += .5) {
    maxTendon.add(new Option(kgf.toFixed(1) + " kgf", String(kgf)))
  }
  maxTendon.value = String(info.limits.peak)
  let list: Candidate[] = [], index = 0, revision: string, seed: number, generation = 0
  let tick = 0, animation = 0, session = "", polling = 0
  const active = () => list[index]
  const fit = select("fit"), hosts = select("hosts")
  const pattern = select("pattern")
  const program = select("program")
  const names = Object.keys(info.cases ?? {})
  for (const group of new Set(names.map(k => info.cases[k].group))) {
    const section = document.createElement("optgroup")
    section.label = group
    const members = names.filter(k => info.cases[k].group === group)
    for (const k of members) section.append(new Option(k, k))
    pattern.append(section)
    program.add(new Option(group + " (" + members.length + ")", group))
  }
  if (names.length) program.add(new Option("Figure 2 + Canonical (" + names.length + ")", "all"))
  else program.disabled = true
  const presetName = (p: Profile) => p.preset?.case || Array.from(pattern.options)
    .find(o => o.value === p.preset?.kind)?.text.split(" · ")[0]
  el("mode").textContent = info.live ? "Live rig" : "Offline"
  el("mode").classList.toggle("live", info.live)
  el("deployment").hidden = el("refresh").hidden = !info.live
  el("motive").toggleAttribute("open", info.live)
  el("check").hidden = !info.live
  fit.replaceChildren(...Object.entries(info.fits).map(([value, label]) => new Option(label, value)))
  const edit = editor(info.limits, seek, () => {
    const c = active()
    c.version++
    c.pending = false
    c.error = c.frames = undefined
    renderRow(index)
    preview()
  })
  let scene: ReturnType<typeof viewer> | undefined
  try { scene = viewer(info, edit.guides) }
  catch { el("scene").textContent = "Enable WebGL to view the simulated arm." }

  function pause() {
    cancelAnimationFrame(animation)
    animation = 0
    button("play").setAttribute("aria-label", "Play")
    el("playIcon").setAttribute("d", "M7 4l13 8-13 8z")
  }
  function seek(next: number, playing = false) {
    if (!playing) pause()
    const end = duration(active())
    tick = Math.min(end, Math.max(0, Math.round(next)))
    input("time").value = String(tick)
    el("clock").textContent = (tick/rate).toFixed(2) + " / " + (end/rate).toFixed(2) + " s"
    edit.sync(tick)
    scene?.seek(tick)
  }
  function play() {
    if (animation) return pause()
    if (tick === duration(active())) seek(0)
    let previous = performance.now(), t = tick
    const step = (now: number) => {
      t += (now - previous) * rate * Number(select("speed").value) / 1000
      previous = now
      seek(t, true)
      if (tick >= duration(active())) pause()
      else animation = requestAnimationFrame(step)
    }
    button("play").setAttribute("aria-label", "Pause")
    el("playIcon").setAttribute("d", "M8 5v14M16 5v14")
    animation = requestAnimationFrame(step)
  }
  button("play").onclick = play
  input("time").oninput = () => seek(input("time").valueAsNumber)

  function preview() {
    const c = active()
    scene?.load(c.frames)
    input("time").max = String(duration(c))
    seek(tick)
    const invalid = !!el("invalid").textContent
    const name = presetName(c.profile)
    el("name").textContent = (c.profile.preset?.case || (name || "Sequence") + " " + nameOf(index)) +
      (c.history.length ? " · Edited" : c.from ? " · From recording" : "")
    el("applyPreset").textContent = "Replace sequence " + nameOf(index) + " and simulate"
    el("preview").textContent = c.pending ? "Simulating…" : c.error ||
      (c.frames ? "" : invalid ? "Check the force ramps" : "Actuation only · Simulate for a new preview")
    el("review").classList.toggle("unavailable", !c.frames)
    el("review").textContent = "Sequence " + nameOf(index) + " · " +
      (c.frames ? "Preview ready" : c.error ? "Preview failed" : c.pending ? "Preview pending" :
        invalid ? "Check the force ramps" : c.history.length ? "Edits not simulated" : "No preview")
    button("simulate").disabled = invalid || !!c.pending
    button("deploy").disabled = invalid || !info.live || !revision || !!session
    progress()
  }
  function progress() {
    const ready = list.filter(c => c.frames).length
    el("progress").textContent = ready + " of " + list.length + " simulated" +
      (list.some(c => c.pending) ? " · " + hosts.selectedOptions[0].text : "")
    button("retry").hidden = !list.some(c => c.error)
  }
  function renderRow(i: number) {
    const c = list[i]
    const row = el("choices").children[i] as HTMLButtonElement
    const status = c.pending ? "Running" : c.frames ? "Ready" : c.error ? "Failed" : c.history.length ? "Edited" : "Queued"
    const seconds = (duration(c) / rate).toFixed(1) + " s"
    const peak = Math.max(...c.profile.values.flat()).toFixed(2)
    row.setAttribute("aria-pressed", String(index === i))
    row.setAttribute("aria-label", "Sequence " + (i+1) + ", " + seconds + ", peak " + peak + " kgf, " + status)
    row.dataset.status = status
    row.title = c.error || presetName(c.profile) || c.from || (c.history.length ? "Edited" : "Novelty score " + c.novelty + " / 100")
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg")
    svg.setAttribute("viewBox", "-1 -2 102 36")
    svg.setAttribute("preserveAspectRatio", "none")
    plot(svg, c.profile, info.limits.peak, 100, 31)
    const fields = [nameOf(i), seconds, peak + " kgf", status].map(text => {
      const span = document.createElement("span")
      span.textContent = text
      return span
    })
    row.replaceChildren(fields[0], svg, ...fields.slice(1))
  }
  function choose(i: number, auto = false) {
    pause()
    index = i
    tick = 0
    list.forEach((_, j) => renderRow(j))
    edit.load(active())
    preview()
    if (auto && active().frames) play()
  }
  function rows() {
    el("choices").replaceChildren(...list.map((_, i) => {
      const row = document.createElement("button")
      row.className = "columns"
      row.onclick = () => choose(i, true)
      return row
    }))
  }

  async function simulate(batch: Candidate[]) {
    const current = generation
    const versions = batch.map(c => ++c.version)
    for (const c of batch) { c.pending = true; c.error = undefined; renderRow(list.indexOf(c)) }
    if (batch.includes(active())) preview()
    progress()
    let frames: Frames[] | undefined, error = ""
    try {
      const result = await post<{frames: Frames[]}>("/simulate", {
        profiles: batch.map(c => c.profile), fit: fit.value, revision,
        hosts: hosts.value === "local" ? [null] : hosts.value.split(","),
      })
      frames = result.frames
    } catch (err) {
      error = (err as Error).message
    }
    if (current !== generation) return
    batch.forEach((c, i) => {
      if (c.version !== versions[i] || !list.includes(c)) return
      c.pending = false
      c.frames = frames?.[i]
      c.error = error
      renderRow(list.indexOf(c))
      if (c === active()) {
        const atStart = !tick && !session
        preview()
        if (atStart && c.frames) {
          const first = c.profile.values.findIndex(row => row.some(v => v > info.limits.preload))
          seek(c.profile.ticks[Math.max(1, first)])
        }
      }
    })
    progress()
  }

  async function queue(candidates: Candidate[]) {
    const current = generation
    const versions = new Map(candidates.map(c => [c, c.version]))
    const next = async () => {
      while (current === generation && candidates.length && !session) {
        const i = Math.max(0, candidates.indexOf(active()))
        const c = candidates.splice(i, 1)[0]
        if (versions.get(c) === c.version) await simulate([c])
      }
    }
    if (hosts.value === "local") await Promise.all([next(), next()])
    else if (candidates.length) await simulate(candidates)
  }
  function recompute() {
    generation++
    for (const c of list) { c.frames = c.error = undefined; c.pending = false }
    choose(index)
    void queue(list.filter(c => valid(c.profile)))
  }
  function valid(p: Profile) {
    return p.values.every((row, i) => !i || row.every((v, j) =>
      Math.abs(v - p.values[i-1][j]) * rate <= (p.ticks[i] - p.ticks[i-1]) * info.limits.slew + 1e-8))
  }
  fit.onchange = hosts.onchange = recompute
  button("simulate").onclick = () => simulate([active()])
  button("retry").onclick = () => queue(list.filter(c => c.error))

  function replace(profile: Profile, from?: string) {
    active().version++
    list[index] = {profile, from, version: 0, history: []}
    choose(index)
    void simulate([active()])
  }

  const first = select("firstMotor"), second = select("secondMotor")
  for (const field of [first, second]) {
    for (let i = 0; i < 6; i++) field.add(new Option("M" + (i+1), String(i)))
  }
  first.onchange = () => {
    if (second.value === first.value) second.value = ""
    for (const option of Array.from(second.options)) option.disabled = option.value === first.value
  }
  first.dispatchEvent(new Event("change"))
  input("peak").max = input("increment").max = String(info.limits.peak)
  const form = el<HTMLFormElement>("presets")
  pattern.onchange = () => {
    const kind = pattern.value
    el("parameters").hidden = !["staircase", "sweep", "long_creep"].includes(kind)
    el("partner").hidden = kind === "long_creep"
    el("rampField").hidden = kind !== "sweep"
    input("peak").value = kind === "staircase" ? "2.5" : "1"
    for (const id of ["increment", "dwell", "cycles"]) input(id).parentElement!.hidden = kind !== "staircase"
    for (const field of form.querySelectorAll("input")) {
      field.disabled = !!field.closest("[hidden]")
      field.required = !field.disabled
    }
  }
  pattern.dispatchEvent(new Event("change"))
  form.oninput = () => { el("presetError").textContent = "" }
  form.onsubmit = async e => {
    e.preventDefault()
    const kind = pattern.value
    const motors = [+first.value]
    if (second.value && kind !== "long_creep") motors.push(+second.value)
    const options = {
      kind, ...(!el("parameters").hidden && { motors, peak: input("peak").valueAsNumber }),
      ...(kind === "sweep" && { ramp: +select("ramp").value }),
      ...(kind === "staircase" && { step: input("increment").valueAsNumber,
        cycles: input("cycles").valueAsNumber, dwell: input("dwell").valueAsNumber }),
    }
    stopUI(true)
    try {
      const profile = await post<Profile>("/preset", {revision, options})
      form.hidePopover()
      replace(profile)
    } catch (err) { el("presetError").textContent = (err as Error).message }
    finally { stopUI(false) }
  }

  function library(data: Library) {
    el("folder").textContent = data.workspace
    el("total").textContent = String(data.recordings.length)
    button("default").disabled = data.workspace === data.defaultWorkspace
    el("coverage").textContent = data.bins
      ? data.bins + " recorded tension combinations · favoring less-used pulls"
      : "No recorded pulls yet · sampling across all six motors"
    el("recordError").textContent = data.skipped ? data.skipped + " unreadable recordings skipped." : ""
    el("history").replaceChildren(...data.recordings.map(r => {
      const row = document.createElement("div"), label = document.createElement("div")
      const use = document.createElement("button")
      label.textContent = new Date(r.time).toLocaleString() + " · " + r.status
      const detail = document.createElement("p")
      detail.textContent = r.error || (r.samples ?? 0) + " commands · " + (r.profile.ticks.at(-1)! / rate).toFixed(1) + " s"
      label.append(detail)
      use.textContent = "Use profile"
      use.onclick = () => {
        el("records").hidePopover()
        replace(structuredClone(r.profile), r.session)
      }
      row.append(label, use)
      const quality = r.poseQuality
      if (quality) {
        const details = document.createElement("details")
        const summary = document.createElement("summary")
        summary.textContent = "Tracking quality"
        details.append(summary)
        details.ontoggle = () => {
          if (details.open && details.childElementCount === 1) details.append(qualityPanel(quality))
        }
        row.append(details)
      }
      return row
    }))
    if (!data.recordings.length) el("history").textContent = "No recordings in this folder."
  }
  async function refresh() {
    el("rest").textContent = info.live ? "Reading mocap…" : "Nominal rest"
    el("checked").textContent = "Checking…"
    el("bodies").replaceChildren()
    const start = await post<Start>("/rest")
      .catch(err => { el("checked").textContent = "Check failed"; throw err })
    revision = start.revision
    el("checked").textContent = "Checked " + new Date().toLocaleTimeString()
    for (const [name, status] of Object.entries(start.bodies)) {
      const row = document.createElement("div")
      row.textContent = name
      if (info.live) {
        const state = document.createElement("span")
        state.textContent = status
        state.classList.toggle("updating", status === "Updating")
        row.append(state)
      }
      el("bodies").append(row)
    }
    const r = start.rest
    el("rest").textContent = r.source === "Nominal" ? "Nominal rest" + (r.warning ? " · Fit unavailable" : "")
      : r.source + " · " + Object.keys(r.markers).map(k => k.slice(4)).join(", ") + " · Fit " + r.error + " mm"
    el("rest").title = r.warning || ""
  }
  async function shuffle() {
    message()
    pause()
    stopUI(true)
    generation++
    try {
      const data = await post<Library & { candidates: Candidate[], seed: number }>("/shuffle", {
        maxTendon: Number(maxTendon.value),
      })
      library(data)
      seed = data.seed
      list = data.candidates.map(c => ({ ...c, history: [], version: 0 }))
      rows()
      choose(0)
      await refresh()
      preview()
      void queue([...list])
    } catch (err) { message(err) }
    finally { stopUI(false) }
  }
  button("shuffle").onclick = shuffle
  button("recheck").onclick = button("refresh").onclick = async () => {
    stopUI(true)
    try { await refresh(); recompute() } catch (err) { message(err) }
    finally { stopUI(false) }
  }
  for (const id of ["choose", "default"]) button(id).onclick = async () => {
    stopUI(true)
    try {
      const data = await post<Library & {revision: string}>("/workspace", {reset: id === "default"})
      library(data)
      el("records").hidePopover()
      if (data.revision !== revision) {
        revision = data.revision
        recompute()
      }
    } catch (err) { el("recordError").textContent = (err as Error).message }
    finally { stopUI(false) }
  }

  function receipt(r: Recording) {
    const box = el("receipt")
    box.hidden = false
    const title = document.createElement("strong")
    title.textContent = "Recording " + r.status + " · " + (r.samples ?? 0) + " commands"
    box.replaceChildren(title)
    if (r.poseQuality) box.append(qualityPanel(r.poseQuality))
    const lines = [r.error, r.mocapError, ...(r.videoIssues ?? []),
      r.final && "Final kgf · " + r.final.map(row => row[0].toFixed(2)).join(" · "),
      r.archive === "pending" ? "Archive pending" : "Archive verified · " + r.name]
    for (const line of lines) if (line) {
      const p = document.createElement("p")
      p.textContent = line
      box.append(p)
    }
    box.scrollIntoView({block: "nearest"})
  }
  async function poll(command = "poll") {
    const id = session
    try {
      const state = await post<Poll>("/" + command, { session })
      if (session !== id) return
      const batch = state.batch
      const summary = batch ? batch.completed + "/" + batch.total + " complete · " +
        Math.round(batch.recorded_s) + " s recorded" : ""
      if (state.done) {
        window.clearInterval(polling)
        session = ""
        el("running").hidden = true
        document.body.classList.remove("batching")
        if (batch) {
          const outcome = batch.completed === batch.total ? "Batch finished" : "Batch stopped"
          message([outcome, summary, state.error].filter(Boolean).join(" · "))
        }
        if (!batch && state.error) message(state.error)
        if (state.result) receipt(state.result)
        if (batch) el("message").scrollIntoView({block: "nearest"})
        try {
          library(await post<Library>("/info"))
          await refresh()
          recompute()
        } catch (err) { message(err) }
        finally { stopUI(false) }
        return
      }
      const phase = state.phase.replace("1/1 approach", "Actuating").replace("1/1 release", "Returning to preload")
      if (batch) {
        el<HTMLProgressElement>("batchProgress").value = batch.completed
        if (batch.missing) el("lastQuality").textContent = "Last run · Missing aligned poses · " +
          Object.entries(batch.missing).map(([name, pct]) =>
            name.slice(4) + " " + (pct === null ? "—" : pct.toFixed(1) + "%")).join(" · ")
        el("phase").textContent = [summary, batch.case, batch.cap && batch.cap.toFixed(1) + " kgf", phase].filter(Boolean).join(" · ")
        return
      }
      el("phase").textContent = "spirob · " + phase
      seek(state.elapsed * rate)
    } catch (err) {
      if (session === id) message("Connection lost. Check the local stop and controller. " + err)
    }
  }
  const dialog = el<HTMLDialogElement>("batch")
  const counts = Array.from(maxTendon.options, (option, i) => {
    const label = document.createElement("label"), field = document.createElement("input")
    field.type = "number"
    field.min = "0"
    field.max = "1000"
    field.required = true
    field.value = String([20,50,50,50][i] ?? 0)
    label.append(option.text, field, "trajectories")
    el("counts").append(label)
    return field
  })
  const cases = names.map(name => {
    const label = document.createElement("label"), field = document.createElement("input")
    field.type = "checkbox"
    field.value = name
    label.append(field, name)
    el("caseList").append(label)
    return field
  })
  const selected = () => cases.filter(f => f.checked && !f.disabled).map(f => f.value)
  function batchTotal() {
    const start = button("startBatch")
    if (program.value) {
      const keys = selected()
      const seconds = keys.reduce((s, k) => s + info.cases[k].seconds, 0)
      el("caseSummary").textContent = keys.length ? Math.ceil(seconds / 60) + " min motion · " +
        Math.max(...keys.map(k => info.cases[k].peak)).toFixed(1) + " kgf max · Original presets, without edits" : ""
      start.disabled = !keys.length
      start.textContent = keys.length ? "Start " + keys.length + " presets on spirob" : "Select a preset"
      return keys.length
    }
    const total = counts.reduce((sum, field) => sum + field.valueAsNumber, 0)
    start.disabled = !counts.every(field => field.validity.valid) || total < 1 || total > 1000
    start.textContent = start.disabled ? "Choose 1–1000 trajectories" : "Start " + total + " trajectories on spirob"
    return total
  }
  el("counts").oninput = batchTotal
  el("caseList").onchange = batchTotal
  program.onchange = () => {
    el("shuffleBatch").hidden = !!program.value
    el("fixedBatch").hidden = !program.value
    for (const field of cases) {
      field.disabled = program.value !== "all" && info.cases[field.value].group !== program.value
      field.parentElement!.hidden = field.disabled
      field.checked = !field.disabled
    }
    batchTotal()
  }
  for (const id of ["allCases", "noCases"]) button(id).onclick = () => {
    for (const field of cases) field.checked = id === "allCases" && !field.disabled
    batchTotal()
  }
  button("setupBatch").onclick = () => {
    batchTotal()
    el("batchDestination").textContent = (input("camera").checked ? "XRKineScope on" : "Video off") +
      " · " + el("folder").textContent
    dialog.showModal()
  }
  button("cancelBatch").onclick = () => dialog.close()
  button("startBatch").onclick = () => { dialog.close(); void deploy(true) }
  button("deploy").onclick = () => deploy(false)
  async function deploy(batch: boolean) {
    if (!info.live || session) return
    pause()
    message()
    stopUI(true)
    el("receipt").hidden = true
    try {
      const result = await post<{session: string}>(batch ? "/batch" : "/deploy", {
        revision, fit: fit.value, video: input("camera").checked, notes: input("notes").value,
        ...(batch ? (program.value ? {cases: selected()} : { counts: counts.map(field => field.valueAsNumber) }) : {
          profile: active().profile,
          ...(active().from ? {from: active().from} : !active().profile.preset && {seed, candidate: index}),
        }),
      })
      session = result.session
      const progress = el<HTMLProgressElement>("batchProgress")
      progress.hidden = !batch
      progress.max = batch ? batchTotal() : 1
      progress.value = 0
      document.body.classList.toggle("batching", batch)
      el("phase").textContent = "Preparing recording"
      el("lastQuality").textContent = ""
      el("running").hidden = false
      polling = window.setInterval(() => poll(), 300)
      void poll()
    } catch (err) { message(err); stopUI(false) }
  }
  button("release").onclick = () => poll("release")
  button("stop").onclick = () => poll("stop")
  window.addEventListener("pagehide", () => {
    if (session) void fetch("/stop", { method: "POST", keepalive: true,
      headers: {"Content-Type":"application/json"}, body: JSON.stringify({session}) })
  })
  await shuffle()
}

main().catch(message)
