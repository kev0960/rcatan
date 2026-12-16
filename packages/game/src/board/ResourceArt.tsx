import type { ReactElement } from "react";
import type { Tile } from "../types";

// Softer than the port colors so the dice tokens stand out on every hex.
const terrainColors: Record<Tile["resource"], string> = {
  wool: "#86b994",
  ore: "#516175",
  brick: "#ae593a",
  lumber: "#1c6042",
  grain: "#d29c41",
  desert: "#bba779",
};

const fir = (
  <path d="M0 0 -9 18 -5 17 -14 31 -8 29 -18 45 -11 43 -22 60 -3 58 -3 67 3 67 3 58 22 60 11 43 18 45 8 29 14 31 5 17 9 18Z" />
);

const sheep = (
  <g fill="#17332a">
    <path d="M-7 2H-4V10H-7ZM4 2H7V10H4Z" />
    <path
      fill="#fffef0"
      stroke="#476442"
      strokeWidth="1.5"
      d="M-10-2Q-10-7-5-6Q0-11 5-7Q11-8 11-2Q15 3 9 5Q6 9 1 6Q-4 9-8 5Q-14 5-10-2Z"
    />
    <path d="M-13-2Q-10-5-7-2L-3-1L-6 1Q-6 7-10 7Q-14 7-14 1L-17-1Z" />
  </g>
);

const wheat = (
  <g fill="#793c05">
    <path d="M0 5V80" fill="none" stroke="#793c05" strokeWidth="2" />
    <path d="M0-6Q-7 2 0 9Q7 2 0-6Z" />
    {[6, 16, 26, 36].map((y) => (
      <path key={y} transform={`translate(0 ${y})`} d="M0 12Q-10 10-10 0Q0 3 0 12Q10 10 10 0Q0 3 0 12Z" />
    ))}
    <path d="M0 75Q-13 64-14 48Q-2 57 0 75Q4 55 13 50Q12 63 0 75Z" />
  </g>
);

// Each scene fills a pointy hex. Leave the middle (50, 58) for the dice
// token so the terrain is identifiable around it, even at phone size.
const terrain: Record<Tile["resource"], ReactElement> = {
  wool: (
    <>
      <path fill="#fffed7" d="M0 0H100V60H0Z" />
      <path fill="#78ae54" d="M0 34Q28 12 61 31T100 33V116H0Z" />
      <path fill="#388648" d="M0 53Q40 55 69 38Q88 29 100 33V116H0Z" />
      <path fill="#cfdf69" d="M0 49Q40 52 100 86V116H0Z" />
      <path fill="#4c9136" d="M0 93Q43 70 100 64V116H0Z" />
      <path fill="#1e6b40" d="M0 82Q32 87 100 105V116H0Z" />
      <g transform="translate(35 26) scale(-.45 .45)">{sheep}</g>
      <g transform="translate(80 51) scale(.52)">{sheep}</g>
      <g transform="translate(51 88) scale(.75)">{sheep}</g>
    </>
  ),
  ore: (
    <>
      <path fill="#bad9ee" d="M0 0H100V116H0Z" />
      <path fill="#15263b" d="M0 76 29 34 34 35 51 9 64 29 70 32 100 85V116H0Z" />
      <path fill="#d2dde3" d="M0 76 29 34 34 35 51 9 43 33 47 31 25 74Z" />
      <path fill="#fff" d="M29 34 34 35 51 9 64 29 70 32 75 41 60 32 61 38 49 26 40 40 40 34 31 44Z" />
      <path fill="#0a1927" d="M0 53 15 29 37 62 55 73 84 25 100 48V116H0Z" />
      <path fill="#a8b9c4" d="M0 53 15 29 10 51 16 47 0 76ZM37 97 84 25 75 56 81 50 64 81Z" />
      <path fill="#fff" d="M4 47 15 29 28 49 17 43 14 49 12 41ZM70 48 84 25 97 44 87 39 85 45 81 38Z" />
      <path fill="#2b4054" d="M0 57 21 68 28 80 44 86 100 52V116H0Z" />
      <path fill="#081524" d="M0 65 47 94 57 92 100 64V116H0Z" />
    </>
  ),
  brick: (
    <>
      <path fill="#ffdfad" d="M0 0H100V116H0Z" />
      <path fill="#bd4a21" d="M0 57 23 42 32 22 56 18 61 22 65 35 82 38 100 56V116H0Z" />
      <path fill="#f79752" d="M0 54 26 39 32 22 52 19 48 33 42 35 40 47 64 43 72 63 0 79Z" />
      <path fill="#8b311b" d="M0 31 18 33 24 52 43 63 65 57 76 35 100 30V116H0Z" />
      <path fill="#ffb669" d="M0 37 18 39 20 44 0 41ZM70 48 100 40V49L67 54ZM0 56 29 60 33 65 0 63Z" />
      <path fill="#ed7e3c" d="M0 66 19 65 39 74 62 75 100 51V116H0Z" />
      <path fill="#84311c" d="M0 75 31 78 41 87 56 86 81 70 100 65V116H0Z" />
      <path fill="#ffae69" d="M0 88 38 93 59 91 100 77V116H0Z" />
      <path fill="#9d3d21" d="M10 90 42 96 58 96 94 87 50 116Z" />
    </>
  ),
  lumber: (
    <>
      <path fill="#b4d890" d="M0 0H100V116H0Z" />
      <g fill="#47865d">
        <g transform="translate(28 20) scale(.75)">{fir}</g>
        <g transform="translate(48 7) scale(.85)">{fir}</g>
        <g transform="translate(67 21) scale(.65)">{fir}</g>
      </g>
      <path fill="#104f36" d="M0 51Q42 73 100 47V116H0Z" />
      <g fill="#042f28">
        <g transform="translate(14 26) scale(.93)">{fir}</g>
        <g transform="translate(85 21)">{fir}</g>
      </g>
      <g fill="#001f19">
        <g transform="translate(32 61) scale(.75)">{fir}</g>
        <g transform="translate(67 53) scale(.85)">{fir}</g>
        <g transform="translate(48 78) scale(.65)">{fir}</g>
      </g>
    </>
  ),
  grain: (
    <>
      <path fill="#fff5b0" d="M0 0H100V116H0Z" />
      <path fill="#cc7a11" d="M0 39Q20 27 55 41T100 40V116H0Z" />
      <path fill="#ffe486" d="M0 64Q58 36 100 35V116H0Z" />
      <path fill="#b86408" d="M0 79 50 49 0 65ZM0 116 50 49 12 116ZM40 116 50 49 60 116ZM88 116 50 49 100 116ZM100 79 50 49 100 65Z" />
      <g transform="translate(15 29) rotate(-14)">{wheat}</g>
      <g transform="translate(50 12) scale(.76)">{wheat}</g>
      <g transform="translate(85 29) rotate(14)">{wheat}</g>
    </>
  ),
  desert: (
    <>
      <path fill="#ffeec6" d="M0 0H100V116H0Z" />
      <path fill="#b18b55" d="M0 56Q30 58 65 41L100 54V116H0Z" />
      <path fill="#f8dc98" d="M0 51Q35 52 100 85V116H0Z" />
      <path fill="#976732" d="M0 86Q50 80 76 67L100 73V116H0Z" />
      <path fill="#ffdb99" d="M0 98Q43 100 100 75V116H0Z" />
    </>
  ),
};

export function ResourcePatterns({ prefix }: { prefix: string }) {
  return (
    <defs>
      {(Object.keys(terrain) as Tile["resource"][]).map((resource) => (
        <pattern
          key={resource}
          id={`${prefix}-${resource}`}
          width="1"
          height="1"
          viewBox="0 0 100 116"
          preserveAspectRatio="none"
        >
          <rect width="100" height="116" fill={terrainColors[resource]} />
          <g opacity={0.28}>{terrain[resource]}</g>
        </pattern>
      ))}
    </defs>
  );
}
