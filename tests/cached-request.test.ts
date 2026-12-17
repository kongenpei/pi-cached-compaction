import assert from "node:assert/strict";
import test from "node:test";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, normalizeContext, type Model } from "@earendil-works/pi-ai";
import { streamSimple } from "@earendil-works/pi-ai/api/anthropic-messages";
import { streamSimple as streamOpenAiResponses } from "@earendil-works/pi-ai/api/openai-responses";
import { convertToLlm, type SessionEntry } from "@earendil-works/pi-coding-agent";
import {
	checkpointSummary,
	isPlainObject,
	keptStart,
	summaryPayload,
	trailingMessages,
	withKimiLongCache,
	withSharedPrefixCache,
	type Payload,
} from "../cached-request.ts";

const user = (text: string, timestamp: number) => ({ role: "user", content: text, timestamp }) as AgentMessage;
const userBlocks = (text: string, timestamp: number) => ({ role: "user", content: [{ type: "text", text }], timestamp }) as AgentMessage;
const entry = (id: string, message: AgentMessage) => ({ type: "message", id, parentId: null, timestamp: "", message }) as SessionEntry;
const none = new Set<string>();
const declares = (...names: string[]) => names.map((name) => ({ name, description: `${name} tool`, parameters: { type: "object", properties: {} } }));

const anthropicModel: Model<"anthropic-messages"> = {
	id: "claude-haiku-5-5",
	name: "Claude Haiku 5.5",
	api: "anthropic-messages",
	provider: "anthropic",
	baseUrl: "http://127.0.0.1:9",
	reasoning: false,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 200_000,
	maxTokens: 8_192,
	compat: { supportsMidConvoSystemMessages: true, supportsMidConvoToolChanges: true },
};

const responsesModel: Model<"openai-responses"> = {
	id: "group/gemini-neon",
	name: "Gemini Neon",
	api: "openai-responses",
	provider: "magpie",
	baseUrl: "http://127.0.0.1:9",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_048_576,
	maxTokens: 65_536,
};

async function anthropicPayload(messages: AgentMessage[]): Promise<Payload> {
	let payload: unknown;
	await streamSimple(anthropicModel, normalizeContext({ messages: convertToLlm(messages) }), {
		apiKey: "test",
		onPayload: (params: unknown) => {
			payload = params;
			throw new Error("stop before sending");
		},
	}).result();
	assert.ok(isPlainObject(payload));
	return payload;
}

async function responsesPayload(messages: AgentMessage[]): Promise<Payload> {
	let payload: unknown;
	await streamOpenAiResponses(responsesModel, normalizeContext({ messages: convertToLlm(messages) }), {
		apiKey: "test",
		onPayload: (params: unknown) => {
			payload = params;
			throw new Error("stop before sending");
		},
	}).result();
	assert.ok(isPlainObject(payload));
	return payload;
}

test("summaryPayload reuses the captured prefix verbatim, updates output limits, and strips trailing effort markers", () => {
	const captured = {
		model: "m",
		system: [{ type: "text", text: "sys", cache_control: { type: "ephemeral" } }],
		tools: [{ name: "codemode" }],
		service_tier: "priority",
		max_tokens: 100,
		messages: [
			{ role: "user", content: [{ type: "text", text: "hi", cache_control: { type: "ephemeral" } }] },
			{ role: "system", content: [], output_config: { effort: "high" } },
		],
	};
	const suffix = {
		model: "m",
		max_tokens: 90,
		messages: [
			{ role: "assistant", content: [{ type: "text", text: "hello" }] },
			{ role: "user", content: [{ type: "text", text: "summarize", cache_control: { type: "ephemeral" } }] },
		],
	};
	assert.deepEqual(summaryPayload(suffix, { payload: captured, key: "messages" }, undefined, none), {
		payload: {
			model: "m",
			system: captured.system,
			tools: captured.tools,
			service_tier: "priority",
			max_tokens: 90,
			messages: [
				captured.messages[0],
				suffix.messages[0],
				suffix.messages[1],
			],
		},
		sharedPrefix: false,
	});
});

test("invalid suffix payloads are rejected without sending", () => {
	const prefix = { payload: { model: "m", messages: [{ role: "user", content: "hi" }] }, key: "messages" };
	assert.deepEqual(summaryPayload("not a payload", prefix, undefined, none), {
		reason: "the provider payload is not an object",
		sharedPrefix: false,
	});
	assert.deepEqual(summaryPayload({ model: "m", messages: [] }, prefix, undefined, none), {
		reason: 'request has no "messages" array',
		sharedPrefix: false,
	});
});

test("reusing captured payload is immune to both hidden tool declarations and forced system prompts", async () => {
	const forced = "You are Pi.\n\n<cwd>\n/workspace\n</cwd>\n\n<botmux_routing>\nuse botmux send\n</botmux_routing>";
	const prompt = userBlocks("check status", 2);
	const reply = fauxAssistantMessage("all good", { timestamp: 4 });
	const instruction = userBlocks("summarize", 5);

	// Captured request sent by Pi after _installHiddenDeclarationsProjection + _installAgentForcedPromptProjection.
	const sentByPi: AgentMessage[] = [
		{ role: "system", content: forced, toolsAdded: declares("codemode"), timestamp: 1 } as AgentMessage,
		prompt,
	];
	const captured = await responsesPayload(sentByPi);
	const suffix = await responsesPayload([reply, instruction]);
	const built = summaryPayload(suffix, { payload: captured, key: "input" }, undefined, none);
	assert.ok("payload" in built);
	// Prefix item 0 (forced developer prompt) and top-level tools are preserved byte-for-byte.
	assert.deepEqual((built.payload.input as unknown[])[0], (captured.input as unknown[])[0]);
	assert.deepEqual((built.payload.input as unknown[])[1], (captured.input as unknown[])[1]);
	assert.deepEqual(built.payload.tools, captured.tools);
	assert.equal((built.payload.input as unknown[]).length, (captured.input as unknown[]).length + (suffix.input as unknown[]).length);
});

test("synthetic msg_pi_* ids in suffix are renumbered when they collide with the captured prefix", () => {
	const captured = {
		model: "group/gemini-neon",
		input: [
			{ role: "developer", content: "sys" },
			{ role: "user", content: [{ type: "input_text", text: "turn 1" }] },
			{ type: "message", role: "assistant", content: [{ type: "output_text", text: "r1", annotations: [] }], status: "completed", id: "msg_pi_0" },
			{ role: "user", content: [{ type: "input_text", text: "turn 2" }] },
		],
	};
	const suffix = {
		model: "group/gemini-neon",
		input: [
			{ type: "message", role: "assistant", content: [{ type: "output_text", text: "r2", annotations: [] }], status: "completed", id: "msg_pi_0" },
			{ role: "user", content: [{ type: "input_text", text: "summarize" }] },
		],
	};
	const built = summaryPayload(suffix, { payload: captured, key: "input" }, undefined, none);
	assert.ok("payload" in built);
	const input = built.payload.input as Array<Record<string, unknown>>;
	assert.equal(input[2].id, "msg_pi_0");
	assert.equal(input[4].id, "msg_pi_4");
	assert.notEqual(input[4].id, input[2].id);
});

test("summary-only tool changes cannot introduce declarations outside the cached prefix", () => {
	const prompt = { role: "user", content: "go" };
	const reply = { role: "assistant", content: "done" };
	const instruction = { role: "user", content: "summarize" };
	const prefix = { payload: { messages: [prompt] }, key: "messages" };
	const text = { type: "text", text: "Keep the notes." };
	const removal = { type: "tool_removal", tool: { name: "search" } };
	const suffix = { messages: [{ role: "system", content: [text, removal] }, reply, instruction] };
	const expected = { messages: [prompt, { role: "system", content: [text] }, reply, instruction] };
	assert.deepEqual(summaryPayload(suffix, prefix, undefined, none), { payload: expected, sharedPrefix: false });

	const input = { payload: { input: [prompt] }, key: "input" };
	for (const type of ["additional_tools", "tool_search_output"]) {
		const update = { type, tools: declares("search") };
		assert.ok("reason" in summaryPayload({ input: [update, reply, instruction] }, input, undefined, none));
	}
});

test("a tool update at the end of the cached request is kept intact and not stripped as effort", () => {
	const prompt = { role: "user", content: "go" };
	const visible = { role: "system", content: [{ type: "tool_addition", tool: { name: "read" } }] };
	const prefix = { payload: { messages: [prompt, visible] }, key: "messages" };
	const suffix = { messages: [{ role: "assistant", content: "done" }, { role: "user", content: "summarize" }] };
	const built = summaryPayload(suffix, prefix, undefined, none);
	assert.ok("payload" in built);
	assert.deepEqual(built.payload.messages, [prompt, visible, ...suffix.messages]);
});

test("anthropic merges adjacent user messages when trailing is empty and respects the 4-breakpoint cap", () => {
	const captured = {
		model: "claude",
		system: [
			{ type: "text", text: "s1", cache_control: { type: "ephemeral" } },
			{ type: "text", text: "s2", cache_control: { type: "ephemeral" } },
		],
		tools: [{ name: "read", cache_control: { type: "ephemeral" } }],
		messages: [{ role: "user", content: [{ type: "text", text: "aborted turn", cache_control: { type: "ephemeral" } }] }],
	};
	const suffix = {
		model: "claude",
		messages: [{ role: "user", content: [{ type: "text", text: "summarize", cache_control: { type: "ephemeral" } }] }],
	};
	const built = summaryPayload(suffix, { payload: captured, key: "messages" }, undefined, none, { mergeAdjacentUser: true });
	assert.ok("payload" in built);
	const messages = built.payload.messages as Array<{ role: string; content: Array<Record<string, unknown>> }>;
	assert.equal(messages.length, 1);
	assert.equal(messages[0].role, "user");
	assert.equal(messages[0].content.length, 2);
	// Prefix had 4 breakpoints already; adding suffix's 5th triggers stripping prefix message cache_control so total stays <= 4.
	assert.equal("cache_control" in messages[0].content[0], false);
	assert.deepEqual(messages[0].content[1], { type: "text", text: "summarize", cache_control: { type: "ephemeral" } });
});

test("cache-neutral fields from suffix are overlaid only when explicitly named", () => {
	const captured = { model: "gpt", tool_choice: "auto", input: [{ role: "user", content: "hi" }] };
	const suffix = { model: "gpt", tool_choice: "none", input: [{ role: "user", content: "summarize" }] };
	const toolChoice = new Set(["tool_choice"]);
	const withoutAllowed = summaryPayload(suffix, { payload: captured, key: "input" }, undefined, none);
	assert.ok("payload" in withoutAllowed);
	assert.equal(withoutAllowed.payload.tool_choice, "auto");

	const withAllowed = summaryPayload(suffix, { payload: captured, key: "input" }, undefined, toolChoice);
	assert.ok("payload" in withAllowed);
	assert.equal(withAllowed.payload.tool_choice, "none");

	const withEffort = { ...captured, input: [...captured.input, { type: "configuration_update", reasoning: { effort: "high" } }] };
	const moved = summaryPayload(suffix, { payload: withEffort, key: "input" }, undefined, toolChoice);
	assert.ok("payload" in moved);
	assert.deepEqual(moved.payload.input, [...captured.input, ...suffix.input]);
});

test("sharedPrefix reflects whether the captured payload carries the project cache key", () => {
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const summarize = { role: "user", content: [{ type: "input_text", text: "summarize" }] };
	const developer = { role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] };
	const captured = { model: "gpt-6-luna", prompt_cache_key: "pi-project", prompt_cache_options: { ttl: "30m" }, input: [developer, turn] };
	const suffix = { model: "gpt-6-luna", prompt_cache_key: "session-1", input: [summarize] };
	const built = summaryPayload(suffix, { payload: captured, key: "input" }, "pi-project", none);
	assert.deepEqual(built, {
		payload: { ...captured, input: [developer, turn, summarize] },
		sharedPrefix: true,
	});
	assert.equal(summaryPayload(suffix, { payload: captured, key: "input" }, undefined, none).sharedPrefix, false);
});

test("anthropic suffix-only serialization appends cleanly onto a real captured anthropic payload", async () => {
	const head: AgentMessage = { role: "system", content: "You are Pi.", toolsAdded: declares("read"), timestamp: 1 };
	const prompt = userBlocks("go", 2);
	const reply = fauxAssistantMessage("done", { timestamp: 4 });
	const instruction = userBlocks("summarize", 5);
	const captured = await anthropicPayload([head, prompt]);
	const suffix = await anthropicPayload([reply, instruction]);
	const built = summaryPayload(suffix, { payload: captured, key: "messages" }, undefined, none, { mergeAdjacentUser: true });
	assert.ok("payload" in built);
	assert.deepEqual(built.payload.system, captured.system);
	assert.deepEqual(built.payload.tools, captured.tools);
	const messages = built.payload.messages as Array<{ role: string }>;
	assert.deepEqual(messages.map((m) => m.role), ["user", "assistant", "user"]);
});

test("trailing messages are the branch entries after the captured transcript", () => {
	const prompt = user("fix the bug", 1);
	const reply = { role: "assistant", content: [{ type: "text", text: "done" }], timestamp: 2 } as AgentMessage;
	const entries = [
		entry("a", prompt),
		{ type: "label", id: "l", parentId: "a", timestamp: "", targetId: "a", label: "x" } as SessionEntry,
		entry("b", reply),
	];
	assert.deepEqual(trailingMessages(entries, [prompt]), { messages: [reply] });
});

test("extension messages after the captured request are trailing, and one that ended it is found by its content and stamp", () => {
	const notice = (id: string, text: string, at: string) =>
		({ type: "custom_message", id, parentId: null, timestamp: at, customType: "subagent-notify", content: text, display: true }) as SessionEntry;
	const reply = { role: "assistant", content: [{ type: "text", text: "noted" }], timestamp: Date.parse("2026-10-21T10:00:06.000Z") } as AgentMessage;
	const entries = [entry("u", user("go", 1)), notice("c1", "run done", "2026-10-21T10:00:05.000Z"), entry("a", reply), notice("c2", "run done", "2026-10-21T10:00:09.000Z")];
	const sent = { role: "custom", customType: "subagent-notify", content: "run done", display: true, timestamp: Date.parse("2026-10-21T10:00:04.000Z") } as AgentMessage;
	const result = trailingMessages(entries, [user("go", 1), sent]);
	assert.ok("messages" in result, JSON.stringify(result));
	assert.deepEqual(result.messages.map((message) => message.role), ["assistant", "custom"]);
});

test("the kept start is the first kept message the request carries, with tool calls quoted and repeats counted from the end", () => {
	const call = (timestamp: number) =>
		({ role: "assistant", content: [{ type: "thinking", thinking: "..." }, { type: "toolCall", id: `t${timestamp}`, name: "bash", arguments: { command: "ls" } }], timestamp }) as AgentMessage;
	const entries = [
		{ type: "thinking_level_change", id: "k", parentId: null, timestamp: "", thinkingLevel: "high" } as SessionEntry,
		{ ...entry("a1", call(1)), parentId: "k" } as SessionEntry,
		{ ...entry("a2", call(2)), parentId: "a1" } as SessionEntry,
	];
	assert.deepEqual(keptStart(entries, "k", [user("start", 0), call(1), call(2)]), { text: '[tool call: bash {"command":"ls"}]', fromEnd: 2, count: 2 });
	const hidden = { role: "bashExecution", command: "git status", output: "", exitCode: 0, cancelled: false, truncated: false, excludeFromContext: true, timestamp: 4 } as AgentMessage;
	const afterHidden = [entry("b", hidden), { ...entry("n", user("next", 5)), parentId: "b" } as SessionEntry];
	assert.deepEqual(keptStart(afterHidden, "b", [hidden, user("next", 5)]), { text: "next", fromEnd: 1, count: 1 });
	const thinkingOnly = { role: "assistant", content: [{ type: "thinking", thinking: "..." }], timestamp: 3 } as AgentMessage;
	assert.equal(keptStart([entry("a3", thinkingOnly)], "a3", [thinkingOnly]), undefined);
});

test("a branch that no longer contains the captured transcript is rejected", () => {
	assert.deepEqual(trailingMessages([entry("a", user("other branch", 5))], [user("fix the bug", 1)]), { reason: "its last message is no longer on this branch" });
	const withSummary = [
		entry("a", user("fix the bug", 1)),
		{ type: "branch_summary", id: "s", parentId: "a", timestamp: "", summary: "...", fromId: "x" } as SessionEntry,
	];
	assert.deepEqual(trailingMessages(withSummary, [user("fix the bug", 1)]), { reason: "a branch_summary entry came after it" });
});

test("a compaction entry the captured request already summarizes does not end the trailing messages", () => {
	const toolResult = user("tool output", 2);
	const call = { role: "assistant", content: [{ type: "text", text: "edit" }], timestamp: 4 } as AgentMessage;
	const compaction = (at: number) => ({ type: "compaction", id: `c${at}`, parentId: null, timestamp: new Date(at).toISOString(), summary: "s", firstKeptEntryId: "a", tokensBefore: 1 }) as SessionEntry;
	const entries = [entry("a", user("fix the bug", 1)), entry("b", toolResult), compaction(3), entry("d", call)];
	const summary = { role: "compactionSummary", summary: "s", tokensBefore: 1, timestamp: 3 } as AgentMessage;
	assert.deepEqual(trailingMessages(entries, [summary, user("fix the bug", 1), toolResult]), { messages: [call] });
	assert.deepEqual(trailingMessages(entries, [user("fix the bug", 1), toolResult]), { reason: "a compaction entry came after it" });
});

test("GPT long retention caches the system prompt for 12 hours under the project's key", () => {
	const turn = { role: "user", content: [{ type: "input_text", text: "fix the bug" }] };
	const options = { ttl: "30m" };
	const request = { model: "gpt-6-luna", prompt_cache_key: "session-1", prompt_cache_options: options, input: [{ role: "developer", content: "You are Pi." }, turn] };
	assert.deepEqual(withSharedPrefixCache(request, "pi-project"), {
		model: "gpt-6-luna",
		prompt_cache_key: "pi-project",
		prompt_cache_options: options,
		input: [{ role: "developer", content: [{ type: "input_text", text: "You are Pi.", prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }] }, turn],
	});
	const uncached = { model: "gpt-6-luna", input: request.input };
	assert.equal(withSharedPrefixCache(uncached, "pi-project"), uncached);
	const noOptions = { model: "gpt-6-luna", prompt_cache_key: "session-1", input: request.input };
	assert.equal(withSharedPrefixCache(noOptions, "pi-project"), noOptions);
});

test("a Kimi request gets the 1-hour cache option only when Pi asked for its longer cache", () => {
	const messages = [{ role: "user", content: "hi" }];
	assert.deepEqual(withKimiLongCache({ model: "kimi-k3", messages, prompt_cache_retention: "24h" }), {
		model: "kimi-k3",
		messages,
		prompt_cache_retention: "24h",
		prompt_cache_options: { mode: "implicit", ttl: "1h" },
	});
	const short = { model: "kimi-k3", messages };
	assert.equal(withKimiLongCache(short), short);
});

test("the summary ends with one set of file lists, merged with the previous compaction's, even when the model copied the old ones", () => {
	const text = "## Goal\nEdit notes.\n\n<modified-files>\nold.txt\n</modified-files>";
	const fileOps = { read: new Set(["a.ts", "notes.txt"]), written: new Set<string>(), edited: new Set(["notes.txt"]) };
	const checkpoint = checkpointSummary(text, fileOps, { readFiles: ["b.ts"], modifiedFiles: ["old.txt"] });

	assert.equal(checkpoint.summary, "## Goal\nEdit notes.\n\n<read-files>\na.ts\nb.ts\n</read-files>\n\n<modified-files>\nnotes.txt\nold.txt\n</modified-files>");
	assert.deepEqual(checkpoint.readFiles, ["a.ts", "b.ts"]);
	assert.deepEqual(checkpoint.modifiedFiles, ["notes.txt", "old.txt"]);
});
