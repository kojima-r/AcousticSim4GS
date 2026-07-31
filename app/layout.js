export const metadata = {
  title: "AcousticSim4GS — Ray Viewer",
  description: "Surface-aligned Gaussian acoustic ray and spatial viewer",
};

export default function RootLayout({ children }) {
  return (
    <html lang="ja">
      <body style={{ margin: 0, background: "#0b0f0e" }}>{children}</body>
    </html>
  );
}
