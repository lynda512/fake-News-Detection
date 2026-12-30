"""Runs the whole training loop on a tiny random Llama, without a download or GPU."""

import json

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    path = tmp_path_factory.mktemp("tiny")
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(["says the state budget tax jobs"],
                            trainers.WordLevelTrainer(special_tokens=["<unk>", "<s>", "</s>"]))
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>").save_pretrained(path)
    config = transformers.LlamaConfig(
        vocab_size=tok.get_vocab_size(), hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    transformers.LlamaForCausalLM(config).save_pretrained(path)
    return path


@pytest.mark.parametrize("task,classes", [("six", 6), ("binary", 2)])
def test_training_end_to_end(tiny_model, tmp_path, task, classes):
    from fnd.train_llama import parse_args, train

    train(parse_args(["--model", str(tiny_model), "--task", task, "--limit", "24",
                      "--epochs", "2", "--batch-size", "8", "--out-dir", str(tmp_path)]))

    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert 0 <= metrics["test"]["accuracy"] <= 1
    predictions = pd.read_csv(tmp_path / "test_predictions.csv")
    probs = predictions.filter(like="p_")
    assert len(predictions) == 24 and probs.shape[1] == classes
    assert probs.sum(axis=1).between(0.999, 1.001).all()
    assert (tmp_path / "adapter" / "adapter_config.json").exists()


def test_only_lora_and_the_classifier_are_trained(tiny_model):
    import torch

    from fnd.train_llama import load_model

    model = load_model(str(tiny_model), ["false", "true"], 2, torch.float16, 4)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert all("lora_" in n or "score" in n for n in trainable)
    assert any("score" in n for n in trainable)
    assert all(p.dtype == torch.float32 for p in trainable.values())


def test_full_run_without_a_gpu_stops_early(monkeypatch):
    import torch

    from fnd.train_llama import parse_args, train

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="No GPU"):
        train(parse_args([]))
