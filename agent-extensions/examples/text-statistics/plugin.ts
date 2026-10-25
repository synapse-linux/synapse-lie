// SPDX-License-Identifier: MIT
import { definePlugin } from "../../sdk/index.js";

export default definePlugin({
  api: 1,
  tools: [{
    name: "measure_text",
    description: "Count Unicode code points, lines and whitespace-separated words in supplied text.",
    effect: "read",
    parameters: {
      type: "object", properties: { text: { type: "string", maxLength: 65536 } },
      required: ["text"], additionalProperties: false,
    },
    execute(arguments_) {
      if (typeof arguments_.text !== "string") throw new Error("Text must be a string");
      const text = arguments_.text;
      return {
        characters: [...text].length,
        lines: text.length ? text.split("\n").length : 0,
        words: text.trim().length ? text.trim().split(/\s+/u).length : 0,
      };
    },
  }],
});
