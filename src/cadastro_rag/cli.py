"""CLI local para indexar, consultar e simular a pipeline de cadastro."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pdm import load_catalog
from .pipeline import Pipeline, material_documents, pdm_documents
from .registry import Registry
from .retrieval import Retriever

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def output(value, path=None):
    text = json.dumps(value, ensure_ascii=False, indent=2)
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({"arquivo": str(target), "gravado": True}, ensure_ascii=False))
    else:
        print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description="MVP de cadastro PDM com recuperação comparável e dados sintéticos.")
    parser.add_argument("command", choices=["search", "process", "batch", "index", "simulate-commit"])
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--mode", choices=["textual", "semantic", "hybrid"], default="hybrid")
    parser.add_argument("--backend", choices=["lsa", "sentence_transformers", "openai_compatible"], default="lsa")
    parser.add_argument("--model", help="Nome/path do modelo neural ou nome do modelo do endpoint.")
    parser.add_argument("--base-url", help="Base URL do endpoint de embeddings compatível, opt-in.")
    parser.add_argument("--query-prefix", default=None)
    parser.add_argument("--document-prefix", default=None)
    parser.add_argument("--allow-model-download", action="store_true", help="Permite ao sentence-transformers baixar o modelo explicitamente escolhido.")
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--embedding-dimensions", type=int, default=1024)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--extractor", choices=["rules", "llm", "anthropic"], default="rules")
    parser.add_argument("--claude-model", help="ID verificado na conta; padrao CLAUDE_MODEL.")
    parser.add_argument("--env-file", type=Path, help="Carrega explicitamente somente variaveis permitidas do arquivo.")
    parser.add_argument("--llm-system-file", type=Path, help="Prompt de sistema nativo; conteudo e hash entram na proveniencia.")
    parser.add_argument("--llm-prompt-version", default="interpretation-v2.1")
    parser.add_argument("--query", default="")
    parser.add_argument("--text", default="")
    parser.add_argument("--annex", default="")
    parser.add_argument("--id", default="DEMO-001")
    parser.add_argument("--center", default="1100")
    parser.add_argument("--request-file", help="Um objeto JSON com o pedido.")
    parser.add_argument("--input", help="Arquivo JSONL para batch.")
    parser.add_argument("--output")
    parser.add_argument("--corpus", choices=["materials", "pdm"], default="materials")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--db", default=str(ROOT / "artifacts" / "registry.sqlite"))
    args = parser.parse_args(argv)
    from .environment import load_environment
    load_environment(args.env_file)
    if args.top_k < 1 or args.top_k > 1000:
        parser.error("top-k deve estar entre 1 e 1000")
    data = Path(args.data_dir)
    catalog = load_catalog(data / "pdm_catalog.json")
    materials = read_jsonl(data / "materials.jsonl")
    options = {"dimensions": args.dimensions, "lazy": True}
    if args.backend != "lsa":
        options.update({"model": args.model, "query_prefix": args.query_prefix, "document_prefix": args.document_prefix})
    if args.backend == "sentence_transformers":
        options["local_files_only"] = not args.allow_model_download
        from .embeddings import EmbeddingProvider
        options["provider"] = EmbeddingProvider(model=args.model, revision=args.revision,
            device=args.device, local_files_only=not args.allow_model_download,
            embedding_dimensions=args.embedding_dimensions)
    if args.backend == "openai_compatible" and args.base_url:
        options["base_url"] = args.base_url
    if args.command in ("search", "index"):
        docs = material_documents(materials) if args.corpus == "materials" else pdm_documents(catalog)
        retriever = Retriever(docs, backend=args.backend, **options)
        if args.command == "search":
            hits = retriever.search(args.query, mode=args.mode, k=args.top_k)
            output({"backend": retriever.describe(), "query": args.query, "mode": args.mode,
                    "resultados": hits}, args.output)
        else:
            target = args.output or str(ROOT / "artifacts" / ("index_" + args.corpus))
            value = retriever.dump_vectors(target)
            output({"indice": str(target), "backend": retriever.describe(), "resultado": value})
        return
    registry = None
    if args.command == "simulate-commit":
        registry = Registry(args.db, catalog)
        registry.seed(materials)
        materials = registry.materials()
    pipeline = Pipeline(catalog, materials, mode=args.mode, semantic_backend=args.backend,
                        extractor=args.extractor, claude_model=args.claude_model,
                        llm_system=args.llm_system_file.read_text(encoding="utf-8") if args.llm_system_file else None,
                        llm_options={"prompt_version": args.llm_prompt_version}, top_k=args.top_k, **options)
    if args.command == "batch":
        if not args.input or not args.output:
            parser.error("batch exige --input e --output")
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with target.open("w", encoding="utf-8") as destination:
            for request in read_jsonl(args.input):
                decision = pipeline.process(request)
                destination.write(json.dumps(decision, ensure_ascii=False) + "\n")
                count += 1
        output({"arquivo": str(target), "pedidos": count, "fixtures_aplicadas": False})
        return
    request = json.loads(Path(args.request_file).read_text(encoding="utf-8")) if args.request_file else {
        "id_pedido": args.id, "texto": args.text, "anexo": args.annex, "centro": args.center}
    if registry:
        # Replay lookup happens within the same transaction guard used by commit.
        # Process fresh requests using the current simulated registry.
        decision = pipeline.process(request)
        if decision["acao"] != "PROPOR_CADASTRO":
            replay = registry.replay(request)
            if replay is not None:
                output({"gravacao": replay}, args.output)
                return
            output({"decisao": decision, "gravacao": {"status": "SEM_NOVA_GRAVACAO"}}, args.output)
            return
        output({"decisao": decision, "gravacao": registry.commit(request, decision)}, args.output)
    else:
        output(pipeline.process(request), args.output)


if __name__ == "__main__":
    main()
