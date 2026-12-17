"""CPU-only checkpoint discovery, TP layout and port reservation checks."""
import json
from pathlib import Path
import pytest
from experiment import BASELINE, service_layout, server_arguments
from model_paths import resolve_model, inspect_model
from services import reserve_control_ports


def checkpoint(path, quantized=False):
    path.mkdir(parents=True)
    config=json.loads((Path(__file__).resolve().parents[5]/'model-metadata/config.json').read_text())
    if quantized:config['quantization_config']={'quant_method':'fp8'}
    (path/'config.json').write_text(json.dumps(config))
    return path


def test_parent_path_discovers_only_original_bf16(tmp_path):
    original=checkpoint(tmp_path/'Qwen3.6-35B-A3B')
    checkpoint(tmp_path/'Qwen3.6-35B-A3B-FP8',True)
    assert resolve_model(tmp_path)==original
    assert resolve_model(original)==original
    assert inspect_model(original)['text_hidden_size']==2048


def test_ambiguous_missing_or_wrong_model_never_picks_arbitrarily(tmp_path):
    with pytest.raises(ValueError,match='Expected one'):resolve_model(tmp_path)
    checkpoint(tmp_path/'Qwen3.6-35B-A3B-a')
    checkpoint(tmp_path/'Qwen3.6-35B-A3B-b')
    with pytest.raises(ValueError,match='candidates'):resolve_model(tmp_path)


def test_quantized_direct_path_rejected(tmp_path):
    model=checkpoint(tmp_path/'model',True)
    with pytest.raises(ValueError,match='BF16'):resolve_model(model)


def test_missing_shards_rejected_before_any_device_access(tmp_path):
    model=checkpoint(tmp_path/'model')
    with pytest.raises(ValueError,match='index.json'):inspect_model(model,True)
    (model/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'a':'shard.safetensors'}}))
    with pytest.raises(ValueError,match='Missing/empty'):inspect_model(model,True)


def test_tp2_layout_disjoint_eight_cards_and_encoder_remains_tp1():
    layout=service_layout(list(map(str,range(8))))
    assert layout==[(False,0,'2,3'),(False,1,'4,5'),(False,2,'6,7'),(True,0,'0'),(True,1,'1')]
    assert sorted(int(x) for _,_,group in layout for x in group.split(','))==list(range(8))
    for producer,_,_ in layout:
        args=server_arguments('cpu',producer,18000,'C')
        assert args[args.index('--tensor-parallel-size')+1]==('1' if producer else '2')
        assert args[args.index('--max-model-len')+1]=='98304'
        assert args[args.index('--max-num-batched-tokens')+1]=='40960'
        assert '--language-model-only' not in args and '--skip-mm-profiling' not in args
    assert BASELINE['store_prefetch_workers']==4
    assert BASELINE['mm_processor_cache_gb']==.3


def test_control_ports_reserve_entire_tp_span(monkeypatch):
    from vllm.utils import network_utils
    # Real free local sockets only; no model, GPU, RDMA or service is started.
    used=set()
    one=reserve_control_ports(used,2)
    assert one in used and one+1 in used
    original=network_utils.get_open_port
    choices=iter([one+1,original()])
    monkeypatch.setattr(network_utils,'get_open_port',lambda:next(choices))
    two=reserve_control_ports(used,1)
    assert two not in (one,one+1)
    assert len(used)==3


def test_single_object_get_implementation_is_unchanged():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import store_client
    import inspect
    source=inspect.getsource(store_client.MooncakeEmbeddingStoreClient.read_tensor_into_buffer)
    assert 'self._read_chunk({key: spec}' in source
    assert not hasattr(store_client.MooncakeEmbeddingStoreClient,'read_tensors_into_buffer')
