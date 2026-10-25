// SPDX-License-Identifier: MIT
/** Trusted plugin API. Types do not replace validation by the C host. */
export type JsonValue = null | boolean | number | string | JsonObject | readonly JsonValue[];
export type JsonObject = { readonly [key: string]: JsonValue };
export type MaybePromise<T> = T | Promise<T>;
export type Effect = "read" | "write" | "command";
export interface PluginContext {
  readonly workspace: string;
  /** Each call must pass through core validation, policy and effect journal.
   * Availability depends on the C-owned callback scope; a data-only callback
   * rejects calls explicitly. Types never grant execution authority. */
  readonly tools: {
    call(name: string, arguments_: JsonObject): Promise<JsonValue>;
  };
}
export interface ToolDefinition {
  readonly name: string;
  readonly description: string;
  /** The host must accept its declared schema profile before registration. */
  readonly parameters: JsonObject;
  readonly effect: Effect;
  /** An object result may report outcome_unknown: true when effects cannot be
   * established. The host retains the workspace latch for explicit resolution.
   * A false marker never overrides a transport or child-operation uncertainty. */
  execute(arguments_: JsonObject, context: PluginContext): MaybePromise<JsonValue>;
}
export interface ToolCall {
  readonly name: string;
  readonly arguments: JsonObject;
}
export interface ToolResult {
  readonly name: string;
  readonly result: JsonValue;
}
export interface RequestDraft {
  readonly messages: readonly JsonObject[];
}
export interface PluginHooks {
  before_request?(request: RequestDraft, context: PluginContext): MaybePromise<RequestDraft>;
  after_request?(response: JsonObject, context: PluginContext): MaybePromise<JsonObject>;
  before_tool?(call: ToolCall, context: PluginContext): MaybePromise<ToolCall>;
  after_tool?(result: ToolResult, context: PluginContext): MaybePromise<ToolResult>;
}
export interface Contribution {
  readonly text: string;
  readonly label: string;
}
export interface Plugin {
  readonly api: 1;
  readonly tools?: readonly ToolDefinition[];
  readonly hooks?: PluginHooks;
  prompt?(context: PluginContext): MaybePromise<readonly Contribution[]>;
  context?(context: PluginContext): MaybePromise<readonly Contribution[]>;
  session?(event: JsonObject, context: PluginContext): MaybePromise<void>;
  cleanup?(): MaybePromise<void>;
}
export function definePlugin(plugin: Plugin): Plugin {
  return Object.freeze(plugin);
}
