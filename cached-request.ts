import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { contentText, type Message } from "@earendil-works/pi-ai";
import {
	buildSessionProjection,
	convertToLlm,
	estimateTokens,
	serializeConversation,
	sessionEntryToContextMessages,
	type FileOperations,
	type SessionBeforeCompactEvent,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";

const CONTEXT_FREE_ENTRY_TYPES = new Set(["custom", "label", "session_info", "usage", "thinking_level_change"]);
const MESSAGE_ARRAY_KEYS = ["messages", "input"] as const;
const OUTPUT_LIMIT_KEYS = new Set(["max_tokens", "max_output_tokens", "max_completion_tokens"]);
const ANTHROPIC_MAX_CACHE_BREAKPOINTS = 4;
const PI_PROMPT_CHARS = 1_200;

export type Payload = Record<string, unknown>;

export interface CachedPrefix {
	payload: Payload;
	key: string;
}

export interface SummaryPayloadOptions {
	mergeAdjacentUser?: boolean;
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function messageArrayKey(payload: Payload): string | undefined {
	return MESSAGE_ARRAY_KEYS.find((key) => Array.isArray(payload[key]));
}

function sameMessage(a: AgentMessage, b: AgentMessage): boolean {
	// Pi stamps a custom message's entry when it saves it, which can be after it was sent.
	if (a.role === "custom" && b.role === "custom") return a.customType === b.customType && JSON.stringify(a.content) === JSON.stringify(b.content);
	if (a.role !== b.role || a.timestamp !== b.timestamp) return false;
	return a.role !== "toolResult" || b.role !== "toolResult" || a.toolCallId === b.toolCallId;
}

function entryMessage(entry: SessionEntry): AgentMessage | undefined {
	if (entry.type === "message") return entry.message;
	if (entry.type === "custom_message") return sessionEntryToContextMessages(entry)[0];
	return undefined;
}

export function trailingMessages(entries: SessionEntry[], transcript: AgentMessage[]): { messages: AgentMessage[] } | { reason: string } {
	const lastIndex = transcript.findLastIndex((message) => message.role !== "system");
	const last = transcript[lastIndex];
	const index = !last
		? -1
		: last.role === "custom"
			? entries.findIndex((entry) => entry.type === "custom_message" && Date.parse(entry.timestamp) >= last.timestamp && sameMessage(sessionEntryToContextMessages(entry)[0], last))
			: entries.findLastIndex((entry) => entry.type === "message" && sameMessage(entry.message, last));
	if (index === -1) return { reason: "its last message is no longer on this branch" };
	const capturedUpdates = transcript.slice(lastIndex + 1);
	const messages: AgentMessage[] = [];
	for (const entry of entries.slice(index + 1)) {
		const message = entryMessage(entry);
		if (message?.role === "system" && capturedUpdates.some((sent) => sameMessage(sent, message))) continue;
		if (message) messages.push(message);
		else if (entry.type === "compaction" && transcript.some((message) => message.role === "compactionSummary" && message.timestamp === Date.parse(entry.timestamp))) continue;
		else if (!CONTEXT_FREE_ENTRY_TYPES.has(entry.type)) return { reason: `a ${entry.type} entry came after it` };
	}
	return { messages };
}

export interface PrefixMismatch {
	reason: string;
	captured?: string;
	rebuilt?: string;
}

function isTrailingEffort(item: unknown): boolean {
	if (!isPlainObject(item)) return false;
	if (item.type === "configuration_update") return true;
	return item.role === "system" && isPlainObject(item.output_config) && "effort" in item.output_config;
}

function countCacheBreakpoints(value: unknown): number {
	if (Array.isArray(value)) return value.reduce((sum, item) => sum + countCacheBreakpoints(item), 0);
	if (!isPlainObject(value)) return 0;
	let count = "cache_control" in value && value.cache_control !== undefined ? 1 : 0;
	for (const [key, field] of Object.entries(value)) {
		if (key !== "cache_control") count += countCacheBreakpoints(field);
	}
	return count;
}

function stripCacheControl(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(stripCacheControl);
	if (!isPlainObject(value)) return value;
	const out: Record<string, unknown> = {};
	for (const [key, field] of Object.entries(value)) {
		if (key !== "cache_control") out[key] = stripCacheControl(field);
	}
	return out;
}

function contentBlocks(content: unknown): unknown[] {
	if (Array.isArray(content)) return content;
	if (typeof content === "string") return [{ type: "text", text: content }];
	return [];
}

function deduplicateSyntheticIds(prefixItems: unknown[], suffixItems: unknown[]): unknown[] {
	const usedIds = new Set<string>();
	for (const item of prefixItems) {
		if (isPlainObject(item) && typeof item.id === "string") usedIds.add(item.id);
	}
	let nextIndex = prefixItems.length;
	return suffixItems.map((item) => {
		if (!isPlainObject(item) || typeof item.id !== "string" || !item.id.startsWith("msg_pi_") || !usedIds.has(item.id)) {
			if (isPlainObject(item) && typeof item.id === "string") usedIds.add(item.id);
			return item;
		}
		let candidate = `msg_pi_${nextIndex++}`;
		while (usedIds.has(candidate)) candidate = `msg_pi_${nextIndex++}`;
		usedIds.add(candidate);
		return { ...item, id: candidate };
	});
}

function sanitizeSuffix(items: unknown[]): unknown[] | PrefixMismatch {
	const cleaned: unknown[] = [];
	for (const item of items) {
		if (isPlainObject(item) && Array.isArray(item.tools) && item.tools.length > 0) {
			return { reason: "the summary adds tool declarations after the cached request" };
		}
		if (isPlainObject(item) && item.role === "system" && Array.isArray(item.content)) {
			if (isTrailingEffort(item)) {
				cleaned.push(item);
				continue;
			}
			const content = item.content.filter((block) => !isPlainObject(block) || (block.type !== "tool_addition" && block.type !== "tool_removal"));
			if (content.length > 0) cleaned.push({ ...item, content });
		} else {
			cleaned.push(item);
		}
	}
	return cleaned;
}

export function withSharedPrefixCache(payload: Payload, cacheKey: string): Payload {
	const input = payload.input;
	if (typeof payload.prompt_cache_key !== "string" || !isPlainObject(payload.prompt_cache_options) || !Array.isArray(input)) return payload;
	const [first, ...rest] = input;
	if (!isPlainObject(first) || first.role !== "developer" || typeof first.content !== "string") return payload;
	const content = [{ type: "input_text", text: first.content, prompt_cache_breakpoint: { mode: "explicit", ttl: "12h" } }];
	return { ...payload, prompt_cache_key: cacheKey, input: [{ ...first, content }, ...rest] };
}

export function withKimiLongCache(payload: Payload): Payload {
	if (payload.prompt_cache_retention !== "24h" || "prompt_cache_options" in payload) return payload;
	return { ...payload, prompt_cache_options: { mode: "implicit", ttl: "1h" } };
}

export function summaryPayload(
	suffixParams: unknown,
	prefix: CachedPrefix,
	sharedKey: string | undefined,
	cacheNeutral: ReadonlySet<string>,
	options?: SummaryPayloadOptions,
): { sharedPrefix: boolean } & ({ payload: Payload } | PrefixMismatch) {
	const sharedPrefix = Boolean(sharedKey && prefix.payload.prompt_cache_key === sharedKey);
	if (!isPlainObject(suffixParams)) return { reason: "the provider payload is not an object", sharedPrefix };
	const rawSuffix = suffixParams[prefix.key];
	if (!Array.isArray(rawSuffix) || rawSuffix.length === 0) return { reason: `request has no "${prefix.key}" array`, sharedPrefix };

	const sanitized = sanitizeSuffix(rawSuffix);
	if (!Array.isArray(sanitized)) return { ...sanitized, sharedPrefix };

	const before = prefix.payload[prefix.key];
	if (!Array.isArray(before)) return { reason: `cached request has no "${prefix.key}" array`, sharedPrefix };
	let end = before.length;
	// The active effort trails the cache breakpoint, and the summary request moves it after the new turns.
	while (end > 0 && isTrailingEffort(before[end - 1])) end--;
	let prefixItems = before.slice(0, end);
	let suffixItems = deduplicateSyntheticIds(prefixItems, sanitized);

	const payload: Payload = { ...prefix.payload };
	for (const field of Object.keys(suffixParams)) {
		if (OUTPUT_LIMIT_KEYS.has(field) || cacheNeutral.has(field)) payload[field] = suffixParams[field];
	}

	// Preserve prefixItems byte-for-byte unless adding the suffix breakpoint would exceed Anthropic's 4-breakpoint cap.
	const nonMessageBreakpoints = Object.entries(payload).reduce(
		(sum, [key, value]) => (key === prefix.key ? sum : sum + countCacheBreakpoints(value)),
		0,
	);
	if (nonMessageBreakpoints + countCacheBreakpoints(prefixItems) + countCacheBreakpoints(suffixItems) > ANTHROPIC_MAX_CACHE_BREAKPOINTS) {
		prefixItems = prefixItems.map(stripCacheControl);
	}

	if (
		options?.mergeAdjacentUser &&
		prefixItems.length > 0 &&
		suffixItems.length > 0 &&
		isPlainObject(prefixItems[prefixItems.length - 1]) &&
		isPlainObject(suffixItems[0]) &&
		prefixItems[prefixItems.length - 1].role === "user" &&
		suffixItems[0].role === "user"
	) {
		const lastPrefix = prefixItems[prefixItems.length - 1] as Record<string, unknown>;
		const firstSuffix = suffixItems[0] as Record<string, unknown>;
		prefixItems = [
			...prefixItems.slice(0, -1),
			{ ...lastPrefix, content: [...contentBlocks(lastPrefix.content), ...contentBlocks(firstSuffix.content)] },
		];
		suffixItems = suffixItems.slice(1);
	}

	payload[prefix.key] = [...prefixItems, ...suffixItems];
	return { payload, sharedPrefix };
}

function messagePreview(message: Message): string | undefined {
	let text: string | undefined;
	if (message.role === "user") {
		text = contentText(message.content);
	} else if (message.role === "assistant") {
		text = message.content
			.flatMap((block) => (block.type === "text" ? [block.text] : block.type === "toolCall" ? [`[tool call: ${block.name} ${JSON.stringify(block.arguments)}]`] : []))
			.join("\n");
	}
	text = text?.trim();
	if (!text) return undefined;
	return text.length > 400 ? `${text.slice(0, 400)}…` : text;
}

export interface KeptStart {
	text: string;
	fromEnd: number;
	count: number;
}

export function keptStart(entries: SessionEntry[], firstKeptEntryId: string, conversation: AgentMessage[]): KeptStart | undefined {
	const projected = buildSessionProjection(entries).entries;
	const start = projected.findIndex((entry) => entry.sourceEntry.id === firstKeptEntryId);
	if (start === -1) return undefined;
	const sent = conversation.filter((message) => convertToLlm([message]).length > 0);
	let at = -1;
	for (const message of projected.slice(start).flatMap((entry) => entry.messages)) {
		at = sent.findLastIndex((candidate) => sameMessage(candidate, message));
		if (at !== -1) break;
	}
	if (at === -1) return undefined;
	const previews = convertToLlm(sent.slice(at)).map(messagePreview);
	const text = previews[0];
	return text ? { text, fromEnd: previews.filter((preview) => preview === text).length, count: previews.length } : undefined;
}

export function summaryInstruction(kept: KeptStart, customInstructions: string | undefined): string {
	const repeated = kept.fromEnd > 1 ? ` Several kept messages begin with this text: it is number ${kept.fromEnd} of them, counting back from the end.` : "";
	const toolCalls = kept.text.includes("[tool call: ") ? " Tool calls are written as [tool call: name arguments]." : "";
	const focus = customInstructions?.trim() ? `\n\nAdditional focus: ${customInstructions.trim()}` : "";
	return `Stop working on the task and do not call any tools. Write a structured context checkpoint summary of the earlier part of the conversation above. Another LLM will continue the work from your summary, followed by the last ${kept.count} messages of the conversation, which stay in context verbatim.

The kept messages start with the message that begins with the text below.${repeated}${toolCalls}

<kept-start>
${kept.text}
</kept-start>

Summarize only the messages before it, as if the conversation ended right there. Done lists only work finished before it. Whatever happens from that message on, including its tool calls, their results, and later replies, has not happened as far as your summary knows: leave it out, or list it under Next Steps if it was already planned.

If the conversation starts with an earlier summary, fold it into the new one: keep its facts, move finished items to Done, and update Next Steps.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by user]
- [Or "(none)" if none were mentioned]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue]
- [Or "(none)" if not applicable]

Keep each section concise. Preserve exact file paths, function names, and error messages. Reply with the summary only, and stop it right before the message that begins with the <kept-start> text.${focus}`;
}

// Pi's chars/4 estimate is scaled by how the provider counted the summary request's messages.
export function piCompactionInput(
	{ messagesToSummarize, turnPrefixMessages, isSplitTurn, previousSummary }: SessionBeforeCompactEvent["preparation"],
	sent: AgentMessage[],
	sentTokens: number,
): number {
	const requestChars = (messages: AgentMessage[]) => serializeConversation(convertToLlm(messages)).length + PI_PROMPT_CHARS;
	const splitTurn = isSplitTurn && turnPrefixMessages.length > 0;
	let chars = splitTurn ? requestChars(turnPrefixMessages) : 0;
	if (!splitTurn || messagesToSummarize.length > 0) chars += requestChars(messagesToSummarize) + (previousSummary?.length ?? 0);
	const estimated = sent.reduce((sum, message) => sum + estimateTokens(message), 0);
	return Math.ceil((chars / 4) * (sentTokens / estimated));
}

// Pi carries file lists forward only from its own compactions, so this merges the previous `details`.
export function checkpointSummary(text: string, fileOps: FileOperations, previousDetails: unknown): { summary: string; readFiles: string[]; modifiedFiles: string[] } {
	const read = new Set(fileOps.read);
	const modified = new Set([...fileOps.written, ...fileOps.edited]);
	if (isPlainObject(previousDetails)) {
		const { readFiles, modifiedFiles } = previousDetails;
		if (Array.isArray(readFiles)) for (const file of readFiles) if (typeof file === "string") read.add(file);
		if (Array.isArray(modifiedFiles)) for (const file of modifiedFiles) if (typeof file === "string") modified.add(file);
	}
	const readFiles = [...read].filter((file) => !modified.has(file)).sort();
	const modifiedFiles = [...modified].sort();
	const sections = [
		text.replace(/<(read-files|modified-files)>[\s\S]*?<\/\1>/g, "").trim(),
		readFiles.length > 0 ? `<read-files>\n${readFiles.join("\n")}\n</read-files>` : "",
		modifiedFiles.length > 0 ? `<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>` : "",
	];
	return { summary: sections.filter(Boolean).join("\n\n"), readFiles, modifiedFiles };
}
