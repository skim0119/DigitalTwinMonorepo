import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export type LiveLinks = { poses: number[][]; radii: number[]; half_lengths: number[] };

export function LiveArm({ links }: { links: LiveLinks | undefined }) {
  const host = useRef<HTMLDivElement>(null);
  const meshes = useRef<THREE.Mesh[]>([]);
  const latest = useRef<LiveLinks | undefined>(links);
  latest.current = links;

  useEffect(() => {
    const element = host.current;
    if (!element) return;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#f8fafc');
    const camera = new THREE.PerspectiveCamera(38, 1, .001, 10);
    camera.up.set(0, 0, 1);
    camera.position.set(.48, -.62, .24);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    element.appendChild(renderer.domElement);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, 0, -.13);
    controls.enableDamping = true;
    scene.add(new THREE.HemisphereLight(0xffffff, 0x9da9b6, 2));
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(.4, -.5, .8); scene.add(light);
    const grid = new THREE.GridHelper(.6, 12, 0xb9c5d1, 0xdce3ea);
    grid.rotation.x = Math.PI / 2; grid.position.z = -.31; scene.add(grid);
    const material = new THREE.MeshStandardMaterial({ color: 0x9faebc, roughness: .48, metalness: .12 });
    const resize = () => {
      const { clientWidth: width, clientHeight: height } = element;
      if (!width || !height) return;
      renderer.setSize(width, height, false);
      camera.aspect = width / height; camera.updateProjectionMatrix();
    };
    const observer = new ResizeObserver(resize); observer.observe(element); resize();
    let frame = 0;
    const draw = () => {
      const current = latest.current;
      if (current && current.poses.length) {
        if (meshes.current.length !== current.poses.length) {
          for (const mesh of meshes.current) { scene.remove(mesh); mesh.geometry.dispose(); }
          meshes.current = current.poses.map((_, i) => {
            const geometry = new THREE.CylinderGeometry(current.radii[i], current.radii[i],
                                                       2 * current.half_lengths[i], 20);
            geometry.rotateX(Math.PI / 2);
            const mesh = new THREE.Mesh(geometry, material); scene.add(mesh); return mesh;
          });
        }
        current.poses.forEach((pose, i) => {
          meshes.current[i].position.set(pose[0], pose[1], pose[2]);
          meshes.current[i].quaternion.set(pose[3], pose[4], pose[5], pose[6]);
        });
      }
      controls.update(); renderer.render(scene, camera);
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => {
      cancelAnimationFrame(frame); observer.disconnect(); controls.dispose();
      for (const mesh of meshes.current) mesh.geometry.dispose();
      meshes.current = []; material.dispose(); grid.geometry.dispose();
      renderer.dispose(); renderer.domElement.remove();
    };
  }, []);
  return <div className="live-arm" ref={host} aria-label="Live 3D simulated arm" />;
}
