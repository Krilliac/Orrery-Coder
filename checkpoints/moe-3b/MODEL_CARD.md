# Orrery 3B MoE

This native BF16 checkpoint has 3,056,315,393 total parameters and 1,294,708,225 nominal active parameters per token. Each of 20 transformer blocks uses one shared expert plus two of five routed experts. It uses a 32,768-token tokenizer and a 2,048-token context.

A pretrained dense Orrery was widened to a 537,997,312-parameter core, continued on programming pairs and licensed code, then instruction tuned. The MoE subsequently trained rank-eight expert adapters, routers and its lookup-memory value projection. Its 629,145,600-parameter CPU lookup table remained frozen. The native export includes the merged expert weights and can run without an adapter package.

Development evaluation passed 2/24 Python tasks and 0/8 workspace tasks. The release files reproduce the verified native tensor payloads. Data were repartitioned into ordinary safetensors with every frozen tensor byte-checked against the trained export. This remains an experimental coding model.

After cloning, run `python fetch_weights.py moe-3b` followed by `python chat.py moe-3b`. [Checksums](weights.json) · [Training sources](../../FOUNDATION_PROVENANCE.md) · [Hardware](../../HARDWARE.md)

## License

The implementation and these released model weights are covered by the repository [MIT license](../../LICENSE). Training sources keep their own notices and terms; see [FOUNDATION_PROVENANCE.md](../../FOUNDATION_PROVENANCE.md) and [notices/](../../notices/).
