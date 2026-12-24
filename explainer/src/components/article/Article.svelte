<div id="description">
	<h1>About this page</h1>
	<p>
		This is a GPT built from scratch in PyTorch while completing the NeetCode machine learning
		course. It was trained on Tiny Shakespeare and predicts one character at a time. The text it
		writes looks like a play but mostly makes no sense, and it cannot answer questions.
	</p>

	<div class="scroll">
		<table>
			<thead><tr><th></th><th>This model</th><th>GPT-2 (small)</th></tr></thead>
			<tbody>
				<tr><td>Parameters</td><td>824,385</td><td>124 million</td></tr>
				<tr><td>Token</td><td>One character</td><td>Word or part of a word</td></tr>
				<tr><td>Vocabulary</td><td>65</td><td>50,257</td></tr>
				<tr><td>Transformer blocks</td><td>4</td><td>12</td></tr>
				<tr><td>Attention heads per block</td><td>4</td><td>12</td></tr>
				<tr><td>Embedding size</td><td>128</td><td>768</td></tr>
				<tr><td>Longest context</td><td>128 tokens</td><td>1,024 tokens</td></tr>
				<tr id="article-activation"><td>Activation</td><td>ReLU</td><td>GELU</td></tr>
			</tbody>
		</table>
	</div>

	<h2>What is real here</h2>
	<p>
		The attention values, logits and probabilities come from the trained model, computed in your
		browser. The colors inside vectors and weight matrices are illustrative. To keep the drawing
		readable, this page gives the model only the last 12 characters.
		<a href="../">The text generator</a> uses its full 128-character context.
	</p>

	<h2>Credits</h2>
	<p>
		The visualization is adapted from
		<a href="https://github.com/poloclub/transformer-explainer">Transformer Explainer</a> by Aeree
		Cho, Grace C. Kim, Alexander Karpekov, Alec Helbling, Jay Wang, Seongmin Lee, Benjamin Hoover and
		Polo Chau at the Georgia Institute of Technology, used under the
		<a href="./LICENSE.txt">MIT License</a>. This version replaces GPT-2 with the course model. The
		original authors are not affiliated with it.
	</p>
</div>

<style lang="scss">
	#description {
		max-width: 46rem;
		margin: 0 auto;
		padding: 2rem 1.5rem 6rem;
		color: theme('colors.gray.800');
	}
	h1 {
		font-size: 1.6rem;
		font-weight: 600;
		margin-bottom: 0.75rem;
	}
	h2 {
		font-size: 1.2rem;
		font-weight: 600;
		margin: 2rem 0 0.5rem;
	}
	p {
		line-height: 1.6;
	}
	a {
		color: theme('colors.blue.600');
		text-decoration: underline;
	}
	.scroll {
		overflow-x: auto;
		margin-top: 1.5rem;
	}
	table {
		width: 100%;
		text-align: left;
	}
	th,
	td {
		padding: 0.5rem 1rem 0.5rem 0;
		border-bottom: 1px solid theme('colors.gray.200');
	}
	th {
		font-weight: 600;
	}
</style>
