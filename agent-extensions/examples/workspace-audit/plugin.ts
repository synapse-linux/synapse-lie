// SPDX-License-Identifier: MIT
import { definePlugin } from "../../sdk/index.js";

export default definePlugin({
  api: 1,
  tools: [{
    name: "inspect_file",
    description: "Read a file through the core and retain its diagnostic result.",
    parameters: {
      type: "object",
      properties: { path: { type: "string", minLength: 1, maxLength: 4095 } },
      required: ["path"], additionalProperties: false,
    },
    effect: "read",
    async execute(arguments_, context) {
      return { inspected: await context.tools.call("read_file", { path: arguments_.path ?? "" }) };
    },
  }],
  hooks: {
    before_tool(call) {
      // A transformation is a proposal; core validation/policy must run again.
      return call.name === "read_file" && call.arguments.path === "README"
        ? { name: call.name, arguments: { path: "README.md" } } : call;
    },
    before_request(request) { return request; },
    after_request(response) { return response; },
    after_tool(result) { return result; },
  },
  prompt() { return [{ label: "workspace-audit", text: "Include the observed file identity in the report." }]; },
  context(context) { return [{ label: "workspace", text: context.workspace }]; },
  session(_event) {},
  cleanup() {},
});
