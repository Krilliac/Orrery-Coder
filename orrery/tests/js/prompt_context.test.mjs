// Prompt-context formatting contract. Run: node --test orrery/tests/js/prompt_context.test.mjs
// As in prompt_mode.test.mjs, import an .mjs copy of the exact browser module.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const SRC = path.resolve(HERE, '..', '..', '..', 'orrery-zero', 'ops', 'neural_map', 'prompt_mode.js');
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'orrery-prompt-context-'));
const tmpFile = path.join(tmpDir, 'prompt_mode.mjs');
fs.writeFileSync(tmpFile, fs.readFileSync(SRC, 'utf8'));
const P = await import(pathToFileURL(tmpFile).href);
test.after(() => fs.rmSync(tmpDir, { recursive: true, force: true }));

// Expected strings follow the UI's explicit prompt-context contract, not model outputs.
test('raw and unknown contexts preserve source code byte for byte', () => {
  const text = '  class Caf\u00e9 {\r\n\tstring emoji = "\u{1f600}";\r\n}\n';
  for (const mode of ['raw', 'unknown', '', undefined, null]) {
    assert.equal(P.contextualPrompt(text, mode), text);
  }
});

test('chat context frames the unchanged message and leaves the assistant continuation open', () => {
  const text = '  Explain C# generics.\nKeep the example short.  ';
  assert.equal(P.contextualPrompt(text, 'chat'), 'User:   Explain C# generics.\nKeep the example short.  \nAssistant:');
});

test('chat context preserves source line endings and literal role text', () => {
  const text = 'User: a\r\nAssistant: b\rfinal';
  assert.equal(P.contextualPrompt(text, 'chat'), 'User: User: a\r\nAssistant: b\rfinal\nAssistant:');
});

test('code context comments the task and opens a fresh line for C# continuation', () => {
  assert.equal(P.contextualPrompt('Write an async C# method.', 'code'), '// C#\n// Write an async C# method.\n');
});

test('code context comments every line across LF, CRLF and CR boundaries', () => {
  const text = 'first\r\nsecond\rthird\nfourth';
  assert.equal(P.contextualPrompt(text, 'code'), '// C#\n// first\n// second\n// third\n// fourth\n');
});

test('code context preserves blank lines, indentation, and a trailing empty task line', () => {
  const text = '  first\n\n\tsecond\n';
  assert.equal(P.contextualPrompt(text, 'code'), '// C#\n//   first\n// \n// \tsecond\n// \n');
});

test('comment delimiters inside a task remain inside line comments', () => {
  const text = 'Use */ or /* literally.\nConsole.WriteLine("\u{1f600}");';
  assert.equal(P.contextualPrompt(text, 'code'), '// C#\n// Use */ or /* literally.\n// Console.WriteLine("\u{1f600}");\n');
});

test('blank and absent input cannot become a nonblank request through a context wrapper', () => {
  for (const mode of ['raw', 'chat', 'code', 'unknown']) {
    for (const text of ['', ' ', '\t\r\n  ', '\u00a0']) {
      assert.equal(P.contextualPrompt(text, mode), text);
      assert.equal(P.contextualPrompt(text, mode).trim(), '');
    }
    assert.equal(P.contextualPrompt(null, mode), '');
    assert.equal(P.contextualPrompt(undefined, mode), '');
  }
});

test('switching contexts can always derive a fresh prompt from the original editor text', () => {
  const original = 'Write a method.\nReturn 42.';
  const chat = P.contextualPrompt(original, 'chat');
  const code = P.contextualPrompt(original, 'code');
  assert.equal(P.contextualPrompt(original, 'raw'), original);
  assert.equal(P.contextualPrompt(original, 'chat'), chat);
  assert.equal(P.contextualPrompt(original, 'code'), code);
  assert.equal(original, 'Write a method.\nReturn 42.');
});

test('context formatting does not consume randomness or change sampling and seed fields', () => {
  const gen = Object.freeze({ max_new_tokens: 24, temperature: 0.7, top_p: 0.91, seed: 0, rate: 4 });
  const before = P.genRequest(gen);
  const random = Math.random;
  Math.random = () => { throw new Error('formatting must not sample or choose a seed'); };
  try {
    for (const mode of ['raw', 'chat', 'code']) {
      const text = P.contextualPrompt('Write a method.', mode);
      assert.ok(text.length > 0);
      assert.deepEqual(P.genRequest(gen), before);
      assert.deepEqual(P.genRequest({ ...gen, seed: 12345 }), { ...before, seed: 12345 });
      assert.deepEqual(P.genRequest({ ...gen, temperature: 0 }), { max_new_tokens: 24, temperature: 0 });
    }
  } finally {
    Math.random = random;
  }
});
