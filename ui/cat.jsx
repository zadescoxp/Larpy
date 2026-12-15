import React from "react";

// The rounded silhouette and animated features are shared with the macOS icon.
export function Cat({ small = false, talking = false, art = false }) {
  return (
    <svg
      viewBox="0 0 200 170"
      aria-hidden="true"
      className={"cat " + (small ? "small " : "") + (talking ? "talking" : "")}
    >
      {!small && !art && (
        <g className="sparkles" fill="#508dff">
          <path
            transform="translate(-12 3)"
            d="M27 65Q29 79 39 80Q29 82 27 95Q25 82 15 80Q25 79 27 65"
          />
          <path
            transform="translate(12 -1)"
            d="M159 18Q161 29 169 31Q161 32 159 43Q157 32 149 31Q157 29 159 18"
          />
          <path
            transform="translate(6 5)"
            d="M178 66Q179 72 185 73Q179 74 178 81Q177 74 171 73Q177 72 178 66"
          />
        </g>
      )}
      <g className="tail">
        <path
          d="M124 139C157 149 174 131 168 112"
          fill="none"
          stroke="white"
          strokeWidth="15"
          strokeLinecap="round"
        />
      </g>
      <path
        fill="white"
        d="M57 145Q55 112 72 99L120 98Q139 112 136 143Q135 155 123 155H70Q58 155 57 145"
      />
      <g className="head">
        <path
          fill="white"
          d="M43 58C41 41 41 13 51 12C59 11 74 26 82 34C92 32 103 32 113 34C122 24 138 9 145 12C153 15 153 45 151 58C157 67 161 79 158 91C155 111 131 121 97 121C63 121 40 111 36 91C33 79 37 67 43 58Z"
        />
        <g fill="#101116" className="eyes">
          <rect x="69" y="61" width="12" height="29" rx="6" />
          <rect x="113" y="61" width="12" height="29" rx="6" />
        </g>
        <g className="mouth">
          <path
            fill="#101116"
            d="M84 87Q84 83 89 85Q97 88 105 85Q111 83 110 89C109 100 104 107 97 107C90 107 85 100 84 87"
          />
          <path fill="#4987ff" d="M89 100Q96 92 105 100Q97 110 89 100" />
          <path fill="white" d="M87 86L93 87L90 92Z M101 87L107 86L104 92Z" />
        </g>
        {!small && (
          <path
            d="M57 90l-3 5m10-4-3 5m71-6-3 5m10-4-3 5"
            stroke="#80acff"
            strokeWidth="3"
            strokeLinecap="round"
          />
        )}
      </g>
      {!small && (
        <g fill="none" stroke="#14161c" strokeWidth="3.3" strokeLinecap="round">
          <path d="M75 136Q78 153 69 155M118 136Q115 153 124 155M96 149V155" />
        </g>
      )}
    </svg>
  );
}
