import { useEffect, useMemo, useState } from "react";
import { useFrame } from "@react-three/fiber";
import { Group, PerspectiveCamera, type WebGLRenderer } from "three";

// Use a separate camera so tracking never overwrites Viser's orbit camera.
// WebXR "local" starts at eye height. The mount is at the world origin,
// slightly above eye level, with the arm hanging down in metres.
export function TwinRender({ inView }: { inView: boolean }) {
  const eyes = useMemo(() => {
    const rig = new Group();
    rig.position.set(0, -0.12, 0.65);
    const camera = new PerspectiveCamera(60, 1, 0.01, 100);
    rig.add(camera);
    rig.updateMatrixWorld();
    return camera;
  }, []);

  // The browser can hide the 2D canvas while the headset is presenting.
  useFrame(({ gl, scene, camera }) => {
    if (gl.xr.isPresenting) gl.render(scene, eyes);
    else if (inView) gl.render(scene, camera);
  }, 1);
  return null;
}

export function ImmerseButton({ gl }: { gl: WebGLRenderer | null }) {
  const [supported, setSupported] = useState(false);
  const [state, setState] = useState<"idle" | "starting" | "active">("idle");
  const [error, setError] = useState("");

  useEffect(() => {
    const xr = navigator.xr;
    if (!window.isSecureContext || !xr || !gl) return;
    let disposed = false;
    async function check() {
      const available = await xr!.isSessionSupported("immersive-vr").catch(() => false);
      if (!disposed) setSupported(available);
    }
    void check();
    xr.addEventListener("devicechange", check);
    return () => {
      disposed = true;
      xr.removeEventListener("devicechange", check);
      void gl.xr.getSession()?.end().catch(() => {});
    };
  }, [gl]);

  if (!supported || !gl) return null;

  async function enter(renderer: WebGLRenderer) {
    setState("starting");
    setError("");
    let session: XRSession | undefined;
    try {
      session = await navigator.xr!.requestSession("immersive-vr");
      session.addEventListener("end", () => setState("idle"), { once: true });
      renderer.xr.setReferenceSpaceType("local");
      await renderer.xr.setSession(session);
      if (renderer.xr.isPresenting) setState("active");
    } catch (reason) {
      await session?.end().catch(() => {});
      setState("idle");
      setError(reason instanceof DOMException && reason.name === "NotAllowedError"
        ? "Allow VR access and try again."
        : "Couldn’t start VR. Check your headset and try again.");
    }
  }

  return (
    <div style={{ position: "absolute", zIndex: 10, bottom: 20, left: "50%",
      transform: "translateX(-50%)", textAlign: "center" }}>
      {error && <div role="alert" style={{ background: "white", color: "#912018", padding: 8 }}>{error}</div>}
      <button type="button" disabled={state === "starting"}
        onClick={() => state === "active" ? void gl.xr.getSession()?.end() : void enter(gl)}
        style={{ background: "#155bb5", color: "white", padding: "14px 24px",
          font: "600 16px system-ui", borderRadius: 24, border: "2px solid white",
          boxShadow: "0 2px 8px #0004", cursor: "pointer" }}>
        {state === "active" ? "Exit VR" : state === "starting" ? "Entering VR…" : "Immerse"}
      </button>
    </div>
  );
}
