export default function ViewerPage() {
  return (
    <iframe
      src="/viewer/index.html"
      title="AcousticSim4GS Ray Viewer"
      style={{ border: 0, display: "block", width: "100vw", height: "100vh" }}
      allow="fullscreen"
    />
  );
}
