using System.Numerics.Tensors;
using Microsoft.Extensions.AI;
using OllamaSharp;

var issueTitles = new[]
{
"Entire service downtime due to database connectivity failures.",
"API latency spike causing requests to time out for end users.",
"High error rates (5xx) reported by monitoring tools like Datadog, New Relic, or CloudWatch.",
"Memory leak causing a service to crash every few hours.",
"Deployment rollback required due to newly introduced bugs."
};


var ollamaUri = new Uri("http://localhost:11434");
var ollama = new OllamaApiClient(ollamaUri);

var models = await ollama.ListLocalModelsAsync();

IEmbeddingGenerator<string, Embedding<float>> embeddingGenerator = new OllamaApiClient(ollamaUri, "all-minilm");

var prompt = "Server ran out of memory";
var query = await embeddingGenerator.GenerateVectorAsync(prompt);
var embeddings = await embeddingGenerator.GenerateAndZipAsync(issueTitles);
var promptEmbedding = await embeddingGenerator.GenerateAsync(prompt);

var topMatches = embeddings.
Select(canditate => new
{
	Text = canditate.Value,
	Similarity = TensorPrimitives.CosineSimilarity(canditate.Embedding.Vector.Span, promptEmbedding.Vector.Span)
})
.OrderByDescending(match => match.Similarity)
.Take(3);

foreach (var match in topMatches)
{
	Console.WriteLine($"Similarity: {match.Similarity} - {match.Text}");
}