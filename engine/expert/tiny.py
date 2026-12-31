# Only for exercising the Qwen4 graph. Random weights cannot generate meaningful answers.
import numpy as np, gguf,sys
rng=np.random.default_rng(864)
w=gguf.GGUFWriter(sys.argv[1],"qwen4exp")
w.add_name('Synthetic-ex9')
depth = 40 if '--deep' in sys.argv else 3
interval = 4 if depth == 40 else 2
if '--ple' in sys.argv:
    w.add_uint32('qwen4exp.embedding_length_per_layer_input',128)
    for k,v in dict(layers=[2],layer_multipliers=[7,11,13],head_offsets=[0,257],head_vocab_sizes=[257,263]).items():
        w.add_key_value('qwen4exp.ple.'+k,v,gguf.GGUFValueType.ARRAY,gguf.GGUFValueType.UINT32 if k=='layers' else gguf.GGUFValueType.UINT64)
    for k,v in dict(ngram_size=3,heads_per_ngram=1,conv_kernel=3,eos_token_id=2).items():
        w.add_uint32('qwen4exp.ple.'+k,v)
if '--qsa' in sys.argv:w.add_array('qwen4exp.attention.compress_ratios',[4 if (i+1)%interval == 0 else 0 for i in range(depth)])
for name,val in dict(context_length=1024,block_count=depth,embedding_length=256,feed_forward_length=256,expert_feed_forward_length=256,expert_shared_feed_forward_length=256,expert_count=12,expert_used_count=8,full_attention_interval=interval,**{'attention.head_count':4,'attention.head_count_kv':2,'attention.key_length':64,'attention.value_length':64,'rope.dimension_count':64,'attention.indexer.head_count':2,'attention.indexer.key_length':64,'attention.indexer.top_k':64,'ssm.conv_kernel':4,'ssm.inner_size':256,'ssm.state_size':64,'ssm.time_step_rank':4,'ssm.group_count':2,'hyper_connection.count':2,'hyper_connection.low_rank':32}).items(): w.add_uint32("qwen4exp."+name,val)
w.add_array("qwen4exp.rope.dimension_sections",[8,12,12,0])
w.add_layer_norm_rms_eps(1e-6)
w.add_tokenizer_model("llama")
w.add_token_list(["<unk>","<s>","</s>"]+[f"<0x{x:02X}>" for x in range(256)]+list(" abcdefghijklmnopqrstuvwxyz▁"))
w.add_token_types([2,3,3]+[6]*256+[1]*28)
w.add_bos_token_id(1); w.add_eos_token_id(2);w.add_unk_token_id(0)
prefix=''
def t(name,*shape,suffix='.weight'):
    a=rng.normal(0,.02,shape[::-1]).astype('f')
    if 'norm' in name:a.fill(1.)
    if name=='ssm_a':a.fill(-1.)
    w.add_tensor(prefix+name+suffix,a)
t('token_embd',256,287);t('output_hc_norm',256,2);t('output_hc_down',512,32);t('output_hc_up',32,512)
if '--ple' in sys.argv: t('per_layer_token_embd',128,520)
for l in range(depth):
    prefix=f'blk.{l}.'
    for k in ['hc_attn_','hc_ffn_']:
        t(k+'norm',256,2);t(k+'up',32,512);t(k+'down_inject',512,34)
    if l==2 and '--ple' in sys.argv:
        t('ple_key',256,512);t('ple_value',256,256)
        for k in ('key','query','conv'):t('ple_norm_'+k,256,2)
        t('ple_conv1d',3,1,512)
    if (l+1)%interval==0:
        for name,size in [('attn_q',512),('attn_k',128),('attn_v',128),('attn_output',256),('indexer.q_proj',128),('indexer.k_proj',64)]:t(name,256,size)
        for k in ('attn_q_norm','attn_k_norm','indexer.q_norm','indexer.k_norm'):t(k,64)
    else:
        t('attn_qkv_gate',256,768);t('ssm_conv1d',4,512);t('ssm_dt',4,suffix='.bias');t('ssm_a',4,suffix='');t('ssm_beta_alpha',256,8);t('ssm_norm',64);t('ssm_out',256,256)
    t('ffn_gate_inp',256,12);t('ffn_gate_inp_shexp',256)
    for k in ['gate','up','down']:
        t('ffn_'+k+'_shexp',256,256)
        a=rng.integers(0,256,(12,256,176),dtype=np.uint8)
        a[:,:,:4]=np.array([.00003,.0004],dtype=np.float16).view('B')
        w.add_tensor(prefix+'ffn_'+k+'_exps.weight',a,raw_dtype=gguf.GGMLQuantizationType.Q5_K)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
