export type Page = "play" | "training";

/** Links between the pages. `className` says where it sits: above the page, or
 * inside the game's menu on narrow screens (see styles.css). */
export default function TopNav({ page, className }: { page: Page; className?: string }) {
  return (
    <nav className={`top-nav${className ? ` ${className}` : ""}`}>
      <a href="#/" className={page === "play" ? "active" : ""}>
        Play
      </a>
      <a href="#/training" className={page === "training" ? "active" : ""}>
        Training
      </a>
    </nav>
  );
}
