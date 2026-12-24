// Bridge to the course model. ../gpt.js and ../model.js are loaded in app.html and
// define the globals GPT and GPT_MODEL; both are shared with the plain demo page.

// Attention is drawn one row per character, so the model reads the last MAX_CHARS characters.
export const MAX_CHARS = 12;

// Whitespace needs a visible form. In the input box only the line break is replaced.
export const toDisplay = (char: string) => (char === '\n' ? '↵' : char === ' ' ? '·' : char);
export const displayToInput = (token: string) => (token === '·' ? ' ' : token);

let gpt: any;

export const loadModel = () => {
	const { GPT, GPT_MODEL } = globalThis as any;
	if (!GPT || !GPT_MODEL) throw new Error('gpt.js or model.js did not load');
	gpt = new GPT(GPT_MODEL);
};

export const cleanInput = (text: string) => {
	const chars = [...text.replace(/\u00a0/g, ' ').replace(/\n/g, '↵')];
	const known = chars.filter((c) => c === '↵' || gpt?.ids.has(c));
	return { text: known.slice(-MAX_CHARS).join(''), skipped: known.length < chars.length };
};

export const encode = (text: string): number[] => gpt.encode(text.replace(/↵/g, '\n'));
export const decode = (id: number): string => toDisplay(gpt.chars[id]);
export const inspect = (ids: number[]) => gpt.inspect(ids);
