// node bench/n1x/long-prefill.mjs URL TRIAL SIZE_K [SIZE_K ...]
// Run sequentially against an idle HC4 server. Both chunk settings receive identical messages.
import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';

const [url, trial, ...sizes] = process.argv.slice(2);
const supportedSizes = ['25', '50', '100', '200'];
if (!url || !/^\d+$/.test(trial) || !sizes.length || sizes.some(s => !supportedSizes.includes(s))) {
  throw new Error('Expected URL, numeric trial and one or more sizes in K (25, 50, 100, 200)');
}
const colors = ['blue', 'red', 'green', 'yellow'];
const sites = ['north', 'south', 'east', 'west'];
const parts = ['roof', 'door', 'floor', 'wall'];
const states = ['dry', 'clean', 'safe', 'ready'];

function fixture(k) {
  const id = Number(trial) * 256 + k;
  let state = id + 1;
  const pick = list => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return list[state >>> 30];
  };
  const answer = colors[(Math.log2(k / 25) + Number(trial)) % colors.length];
  const log = [];
  // Use 16 tokens per record as the initial estimate. Calibrate the record count on the actual template.
  for (let i = 0; i < k * 100; i++) {
    log.push(`At the ${pick(sites)} site the ${pick(parts)} was ${pick(states)}. The team filed the report.\n`);
  }
  function render(n) {
    const mid = Math.floor(n / 2);
    return `Case ${id}. Read the inspection log and answer the question after it.\n` +
      log.slice(0, mid).join('') + `Supervisor entry: the authorization color is ${answer}.\n` +
      log.slice(mid, n).join('') + 'What is the authorization color? Reply with only the color word.';
  }
  return { answer, render };
}

async function run(k) {
  const { answer, render } = fixture(k);
  const target = k * 1024;
  let rows = Math.floor(target / 16);
  const model = 'infernix-hc4';
  const reasoning = { effort: 'none' };
  for (let i = 0; i < 3; i++) {
    const count = await fetch(url + '/v1/responses/input_tokens', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ model, input: render(rows), reasoning })
    });
    if (!count.ok) throw new Error(await count.text());
    const { input_tokens: tokens } = await count.json();
    if (Math.abs(tokens - target) < 16) break;
    rows += Math.round((target - tokens) * rows / tokens);
  }
  const prompt = render(rows);
  const body = JSON.stringify({ model, messages: [{role: 'user', content: prompt}], temperature: 0,
    enable_thinking: false, max_tokens: 12, stream: true, stream_options: {include_usage: true} });
  const start = performance.now();
  const res = await fetch(url + '/v1/chat/completions', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body
  });
  if (!res.ok) throw new Error(await res.text());
  let buffer = '', output = '', first, timings, usage, done = false;
  for await (const piece of res.body.pipeThrough(new TextDecoderStream())) {
    buffer += piece;
    let newline;
    while ((newline = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, newline).trimEnd();
      buffer = buffer.slice(newline + 1);
      if (!line.startsWith('data: ')) continue;
      if (line === 'data: [DONE]') { done = true; continue; }
      const event = JSON.parse(line.slice(6));
      if (event.error) throw new Error(JSON.stringify(event.error));
      const content = event.choices?.[0]?.delta?.content;
      if (content) { first ??= (performance.now() - start) / 1000; output += content; }
      timings = event.timings ?? timings;
      usage = event.usage ?? usage;
    }
  }
  const validTiming = Boolean(done && first > 0 && timings?.cache_n === 0 &&
    timings.prompt_n === usage?.prompt_tokens && Math.abs(timings.prompt_n - target) < 64);
  const correct = output.trim().toLowerCase() === answer;
  console.log(JSON.stringify({ trial: Number(trial), k, sha256: createHash('sha256').update(prompt).digest('hex'),
    first_s: first, client_tps: usage?.prompt_tokens / first, timings, usage, output, answer, correct, validTiming }));
  if (!validTiming || !correct) process.exitCode = 1;
}

for (const size of sizes) await run(Number(size));
