"""Four closed CPU recovery profiles; byte evidence only, no runtime authority."""

import json
from dataclasses import dataclass, field

from tools.t9_cpu_recovery.contracts import (
    canonical,
    file_ref,
    hash_value,
    integer,
    require,
    sha,
    validate_ref,
)

CONFIG_BYTES = 65536
PROFILE_PROTOCOL = "t9cpu-config-profile2048-v1"

# Full literal variants, frozen independently from runtime/native configuration.
_PROFILE_BLOBS = (
    (
        "scripted",
        1,
        (
            b'{"B":4,"K":1,"grpo":{"B":4,"B_max":8,"G":4,"K":1,"asynchronous_rollouts":fal'
            b'se,"beta":"0x1.47ae147ae147bp-5","beta_loss_controls":["0x0.0p+0","0x1.47ae1'
            b'47ae147bp-5"],"epsilon":"0x1.999999999999ap-3","generation_batch_size":4,"ge'
            b'neration_call_overrides":{"disable_compile":true},"generation_config":{"_fro'
            b'm_model_config":false,"assistant_confidence_threshold":"0x1.999999999999ap-2'
            b'","assistant_early_exit":null,"assistant_lookbehind":10,"bad_words_ids":null'
            b',"begin_suppress_tokens":null,"bos_token_id":null,"cache_config":null,"cache'
            b'_implementation":"dynamic","constraints":null,"decoder_start_token_id":null,'
            b'"disable_compile":false,"diversity_penalty":"0x0.0p+0","do_sample":true,"dol'
            b'a_layers":null,"early_stopping":false,"encoder_no_repeat_ngram_size":0,"enco'
            b'der_repetition_penalty":"0x1.0000000000000p+0","eos_token_id":1,"epsilon_cut'
            b'off":"0x0.0p+0","eta_cutoff":"0x0.0p+0","exponential_decay_length_penalty":n'
            b'ull,"force_words_ids":null,"forced_bos_token_id":null,"forced_eos_token_id":'
            b'null,"guidance_scale":null,"is_assistant":false,"length_penalty":"0x1.000000'
            b'0000000p+0","low_memory":null,"max_length":20,"max_matching_ngram_size":null'
            b',"max_new_tokens":256,"max_time":null,"min_length":0,"min_new_tokens":0,"min'
            b'_p":null,"no_repeat_ngram_size":0,"num_assistant_tokens":20,"num_assistant_t'
            b'okens_schedule":"constant","num_beam_groups":1,"num_beams":1,"num_return_seq'
            b'uences":1,"output_attentions":false,"output_hidden_states":false,"output_log'
            b'its":false,"output_scores":false,"pad_token_id":0,"penalty_alpha":null,"pref'
            b'ill_chunk_size":null,"prompt_lookup_num_tokens":null,"remove_invalid_values"'
            b':false,"renormalize_logits":false,"repetition_penalty":"0x1.0000000000000p+0'
            b'","return_dict_in_generate":false,"return_legacy_cache":null,"sequence_bias"'
            b':null,"stop_strings":null,"suppress_tokens":null,"target_lookbehind":10,"tem'
            b'perature":"0x1.0000000000000p+0","token_healing":false,"top_k":0,"top_p":"0x'
            b'1.0000000000000p+0","transformers_version":"4.57.6","typical_p":"0x1.0000000'
            b'000000p+0","use_cache":true,"watermarking_config":null},"gradient_accumulati'
            b'on_steps":1,"importance_sampling_level":"token","loss_type":"grpo","mask_tru'
            b'ncated_completions":false,"max_completion_length":256,"max_grad_norm":"0x1.0'
            b'000000000000p+0","max_prompt_tokens":2048,"num_iterations":1,"per_device_tra'
            b'in_batch_size":4,"processes":1,"sampled_completion_cap":8,"scale_rewards":"g'
            b'roup","scripted_completion_cap":256,"steps_per_generation":1,"temperature":"'
            b'0x1.0000000000000p+0","train_updates":3,"vllm":false},"kind":"t9cpu_config_v'
            b'3","lora":{"alpha":4,"bias":"none","dropout":"0x0.0p+0","init_lora_weights":'
            b'true,"lora_bias":false,"modules_to_save":null,"r":2,"target_modules":["q_pro'
            b'j","v_proj"],"task_type":"CAUSAL_LM","test_initial_B":"0x1.3333333333333p-3"'
            b',"use_dora":false,"use_rslora":false},"mode":"scripted","model":{"attention_'
            b'bias":false,"attention_dropout":"0x0.0p+0","attention_implementation":"eager'
            b'","bos_token_id":null,"eos_token_id":1,"head_dim":8,"hidden_act":"silu","hid'
            b'den_size":32,"initializer_range":"0x1.47ae147ae147bp-6","intermediate_size":'
            b'64,"layer_types":["full_attention"],"max_position_embeddings":4096,"max_wind'
            b'ow_layers":28,"num_attention_heads":4,"num_hidden_layers":1,"num_key_value_h'
            b'eads":2,"pad_token_id":0,"rms_norm_eps":"0x1.0c6f7a0b5ed8dp-20","rope_scalin'
            b'g":null,"rope_theta":"0x1.3880000000000p+13","sliding_window":4096,"tie_word'
            b'_embeddings":true,"use_cache":true,"use_sliding_window":false,"vocab_size":1'
            b'01},"optimizer":{"amsgrad":false,"betas":["0x1.ccccccccccccdp-1","0x1.ff7ced'
            b'916872bp-1"],"capturable":false,"decoupled_weight_decay":true,"differentiabl'
            b'e":false,"eps":"0x1.5798ee2308c3ap-27","foreach":false,"fused":false,"kind":'
            b'"AdamW","lr":"0x1.89374bc6a7efap-9","maximize":false,"parameter_groups":1,"p'
            b'arameter_order":"sorted_full_trainable_names","weight_decay":"0x0.0p+0"},"pr'
            b'otocol":"t9cpu-config-profile2048-v1","rng_roles":{"explicit_generators":[],'
            b'"global_streams":["python","numpy","torch_cpu"],"schedule":[0,0,0],"selectio'
            b'n":{"generator_state":null,"mode":"fixed_indexed","rng_role":"none","seed_co'
            b'nsumed":false,"shuffle":false}},"scheduler":{"gamma":"0x1.999999999999ap-1",'
            b'"kind":"StepLR","last_epoch_constructor":-1,"step_size":1},"schema_version":'
            b'3,"seeds":{"data_seed_configured_unused":20261202,"model":20261130,"training'
            b'":20261201},"tokenizer":{"alphabet_codepoints":[9,10,13,32,33,34,35,36,37,38'
            b",39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,"
            b"64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,8"
            b"9,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,"
            b'111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126],"automatic_'
            b'BOS_EOS":false,"clean_up_tokenization_spaces":false,"completion_padding_side'
            b'":"right","decode_skip_special_tokens":true,"decoder":"Fuse","first_characte'
            b'r_id":3,"kind":"ascii-wordlevel-v1","normalizer":null,"postprocessor":null,"'
            b'prompt_padding_side":"left","special_tokens":{"EOS":{"id":1,"text":"<eos>"},'
            b'"PAD":{"id":0,"text":"<pad>"},"UNK":{"id":2,"text":"<unk>"}},"split_behavior'
            b'":"isolated","split_pattern":"[\\\\s\\\\S]","vocab_size":101}}'
        ),
        "47231697fe64cf9d7cbb10714ce58b0a898653400f2546720580ba21ee559b59",
    ),
    (
        "scripted",
        2,
        (
            b'{"B":8,"K":2,"grpo":{"B":8,"B_max":8,"G":4,"K":2,"asynchronous_rollouts":fal'
            b'se,"beta":"0x1.47ae147ae147bp-5","beta_loss_controls":["0x0.0p+0","0x1.47ae1'
            b'47ae147bp-5"],"epsilon":"0x1.999999999999ap-3","generation_batch_size":8,"ge'
            b'neration_call_overrides":{"disable_compile":true},"generation_config":{"_fro'
            b'm_model_config":false,"assistant_confidence_threshold":"0x1.999999999999ap-2'
            b'","assistant_early_exit":null,"assistant_lookbehind":10,"bad_words_ids":null'
            b',"begin_suppress_tokens":null,"bos_token_id":null,"cache_config":null,"cache'
            b'_implementation":"dynamic","constraints":null,"decoder_start_token_id":null,'
            b'"disable_compile":false,"diversity_penalty":"0x0.0p+0","do_sample":true,"dol'
            b'a_layers":null,"early_stopping":false,"encoder_no_repeat_ngram_size":0,"enco'
            b'der_repetition_penalty":"0x1.0000000000000p+0","eos_token_id":1,"epsilon_cut'
            b'off":"0x0.0p+0","eta_cutoff":"0x0.0p+0","exponential_decay_length_penalty":n'
            b'ull,"force_words_ids":null,"forced_bos_token_id":null,"forced_eos_token_id":'
            b'null,"guidance_scale":null,"is_assistant":false,"length_penalty":"0x1.000000'
            b'0000000p+0","low_memory":null,"max_length":20,"max_matching_ngram_size":null'
            b',"max_new_tokens":256,"max_time":null,"min_length":0,"min_new_tokens":0,"min'
            b'_p":null,"no_repeat_ngram_size":0,"num_assistant_tokens":20,"num_assistant_t'
            b'okens_schedule":"constant","num_beam_groups":1,"num_beams":1,"num_return_seq'
            b'uences":1,"output_attentions":false,"output_hidden_states":false,"output_log'
            b'its":false,"output_scores":false,"pad_token_id":0,"penalty_alpha":null,"pref'
            b'ill_chunk_size":null,"prompt_lookup_num_tokens":null,"remove_invalid_values"'
            b':false,"renormalize_logits":false,"repetition_penalty":"0x1.0000000000000p+0'
            b'","return_dict_in_generate":false,"return_legacy_cache":null,"sequence_bias"'
            b':null,"stop_strings":null,"suppress_tokens":null,"target_lookbehind":10,"tem'
            b'perature":"0x1.0000000000000p+0","token_healing":false,"top_k":0,"top_p":"0x'
            b'1.0000000000000p+0","transformers_version":"4.57.6","typical_p":"0x1.0000000'
            b'000000p+0","use_cache":true,"watermarking_config":null},"gradient_accumulati'
            b'on_steps":1,"importance_sampling_level":"token","loss_type":"grpo","mask_tru'
            b'ncated_completions":false,"max_completion_length":256,"max_grad_norm":"0x1.0'
            b'000000000000p+0","max_prompt_tokens":2048,"num_iterations":1,"per_device_tra'
            b'in_batch_size":8,"processes":1,"sampled_completion_cap":8,"scale_rewards":"g'
            b'roup","scripted_completion_cap":256,"steps_per_generation":1,"temperature":"'
            b'0x1.0000000000000p+0","train_updates":3,"vllm":false},"kind":"t9cpu_config_v'
            b'3","lora":{"alpha":4,"bias":"none","dropout":"0x0.0p+0","init_lora_weights":'
            b'true,"lora_bias":false,"modules_to_save":null,"r":2,"target_modules":["q_pro'
            b'j","v_proj"],"task_type":"CAUSAL_LM","test_initial_B":"0x1.3333333333333p-3"'
            b',"use_dora":false,"use_rslora":false},"mode":"scripted","model":{"attention_'
            b'bias":false,"attention_dropout":"0x0.0p+0","attention_implementation":"eager'
            b'","bos_token_id":null,"eos_token_id":1,"head_dim":8,"hidden_act":"silu","hid'
            b'den_size":32,"initializer_range":"0x1.47ae147ae147bp-6","intermediate_size":'
            b'64,"layer_types":["full_attention"],"max_position_embeddings":4096,"max_wind'
            b'ow_layers":28,"num_attention_heads":4,"num_hidden_layers":1,"num_key_value_h'
            b'eads":2,"pad_token_id":0,"rms_norm_eps":"0x1.0c6f7a0b5ed8dp-20","rope_scalin'
            b'g":null,"rope_theta":"0x1.3880000000000p+13","sliding_window":4096,"tie_word'
            b'_embeddings":true,"use_cache":true,"use_sliding_window":false,"vocab_size":1'
            b'01},"optimizer":{"amsgrad":false,"betas":["0x1.ccccccccccccdp-1","0x1.ff7ced'
            b'916872bp-1"],"capturable":false,"decoupled_weight_decay":true,"differentiabl'
            b'e":false,"eps":"0x1.5798ee2308c3ap-27","foreach":false,"fused":false,"kind":'
            b'"AdamW","lr":"0x1.89374bc6a7efap-9","maximize":false,"parameter_groups":1,"p'
            b'arameter_order":"sorted_full_trainable_names","weight_decay":"0x0.0p+0"},"pr'
            b'otocol":"t9cpu-config-profile2048-v1","rng_roles":{"explicit_generators":[],'
            b'"global_streams":["python","numpy","torch_cpu"],"schedule":[0,0,0],"selectio'
            b'n":{"generator_state":null,"mode":"fixed_indexed","rng_role":"none","seed_co'
            b'nsumed":false,"shuffle":false}},"scheduler":{"gamma":"0x1.999999999999ap-1",'
            b'"kind":"StepLR","last_epoch_constructor":-1,"step_size":1},"schema_version":'
            b'3,"seeds":{"data_seed_configured_unused":20261202,"model":20261130,"training'
            b'":20261201},"tokenizer":{"alphabet_codepoints":[9,10,13,32,33,34,35,36,37,38'
            b",39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,"
            b"64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,8"
            b"9,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,"
            b'111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126],"automatic_'
            b'BOS_EOS":false,"clean_up_tokenization_spaces":false,"completion_padding_side'
            b'":"right","decode_skip_special_tokens":true,"decoder":"Fuse","first_characte'
            b'r_id":3,"kind":"ascii-wordlevel-v1","normalizer":null,"postprocessor":null,"'
            b'prompt_padding_side":"left","special_tokens":{"EOS":{"id":1,"text":"<eos>"},'
            b'"PAD":{"id":0,"text":"<pad>"},"UNK":{"id":2,"text":"<unk>"}},"split_behavior'
            b'":"isolated","split_pattern":"[\\\\s\\\\S]","vocab_size":101}}'
        ),
        "bb7866ec2beb107a67343be179f5b3678e548fd41fd6839f31fcdf57552d65ac",
    ),
    (
        "sampled",
        1,
        (
            b'{"B":4,"K":1,"grpo":{"B":4,"B_max":8,"G":4,"K":1,"asynchronous_rollouts":fal'
            b'se,"beta":"0x1.47ae147ae147bp-5","beta_loss_controls":["0x0.0p+0","0x1.47ae1'
            b'47ae147bp-5"],"epsilon":"0x1.999999999999ap-3","generation_batch_size":4,"ge'
            b'neration_call_overrides":{"disable_compile":true},"generation_config":{"_fro'
            b'm_model_config":false,"assistant_confidence_threshold":"0x1.999999999999ap-2'
            b'","assistant_early_exit":null,"assistant_lookbehind":10,"bad_words_ids":null'
            b',"begin_suppress_tokens":null,"bos_token_id":null,"cache_config":null,"cache'
            b'_implementation":"dynamic","constraints":null,"decoder_start_token_id":null,'
            b'"disable_compile":false,"diversity_penalty":"0x0.0p+0","do_sample":true,"dol'
            b'a_layers":null,"early_stopping":false,"encoder_no_repeat_ngram_size":0,"enco'
            b'der_repetition_penalty":"0x1.0000000000000p+0","eos_token_id":1,"epsilon_cut'
            b'off":"0x0.0p+0","eta_cutoff":"0x0.0p+0","exponential_decay_length_penalty":n'
            b'ull,"force_words_ids":null,"forced_bos_token_id":null,"forced_eos_token_id":'
            b'null,"guidance_scale":null,"is_assistant":false,"length_penalty":"0x1.000000'
            b'0000000p+0","low_memory":null,"max_length":20,"max_matching_ngram_size":null'
            b',"max_new_tokens":8,"max_time":null,"min_length":0,"min_new_tokens":0,"min_p'
            b'":null,"no_repeat_ngram_size":0,"num_assistant_tokens":20,"num_assistant_tok'
            b'ens_schedule":"constant","num_beam_groups":1,"num_beams":1,"num_return_seque'
            b'nces":1,"output_attentions":false,"output_hidden_states":false,"output_logit'
            b's":false,"output_scores":false,"pad_token_id":0,"penalty_alpha":null,"prefil'
            b'l_chunk_size":null,"prompt_lookup_num_tokens":null,"remove_invalid_values":f'
            b'alse,"renormalize_logits":false,"repetition_penalty":"0x1.0000000000000p+0",'
            b'"return_dict_in_generate":false,"return_legacy_cache":null,"sequence_bias":n'
            b'ull,"stop_strings":null,"suppress_tokens":null,"target_lookbehind":10,"tempe'
            b'rature":"0x1.0000000000000p+0","token_healing":false,"top_k":0,"top_p":"0x1.'
            b'0000000000000p+0","transformers_version":"4.57.6","typical_p":"0x1.000000000'
            b'0000p+0","use_cache":true,"watermarking_config":null},"gradient_accumulation'
            b'_steps":1,"importance_sampling_level":"token","loss_type":"grpo","mask_trunc'
            b'ated_completions":false,"max_completion_length":8,"max_grad_norm":"0x1.00000'
            b'00000000p+0","max_prompt_tokens":2048,"num_iterations":1,"per_device_train_b'
            b'atch_size":4,"processes":1,"sampled_completion_cap":8,"scale_rewards":"group'
            b'","scripted_completion_cap":256,"steps_per_generation":1,"temperature":"0x1.'
            b'0000000000000p+0","train_updates":3,"vllm":false},"kind":"t9cpu_config_v3","'
            b'lora":{"alpha":4,"bias":"none","dropout":"0x0.0p+0","init_lora_weights":true'
            b',"lora_bias":false,"modules_to_save":null,"r":2,"target_modules":["q_proj","'
            b'v_proj"],"task_type":"CAUSAL_LM","test_initial_B":"0x1.3333333333333p-3","us'
            b'e_dora":false,"use_rslora":false},"mode":"sampled","model":{"attention_bias"'
            b':false,"attention_dropout":"0x0.0p+0","attention_implementation":"eager","bo'
            b's_token_id":null,"eos_token_id":1,"head_dim":8,"hidden_act":"silu","hidden_s'
            b'ize":32,"initializer_range":"0x1.47ae147ae147bp-6","intermediate_size":64,"l'
            b'ayer_types":["full_attention"],"max_position_embeddings":4096,"max_window_la'
            b'yers":28,"num_attention_heads":4,"num_hidden_layers":1,"num_key_value_heads"'
            b':2,"pad_token_id":0,"rms_norm_eps":"0x1.0c6f7a0b5ed8dp-20","rope_scaling":nu'
            b'll,"rope_theta":"0x1.3880000000000p+13","sliding_window":4096,"tie_word_embe'
            b'ddings":true,"use_cache":true,"use_sliding_window":false,"vocab_size":101},"'
            b'optimizer":{"amsgrad":false,"betas":["0x1.ccccccccccccdp-1","0x1.ff7ced91687'
            b'2bp-1"],"capturable":false,"decoupled_weight_decay":true,"differentiable":fa'
            b'lse,"eps":"0x1.5798ee2308c3ap-27","foreach":false,"fused":false,"kind":"Adam'
            b'W","lr":"0x1.89374bc6a7efap-9","maximize":false,"parameter_groups":1,"parame'
            b'ter_order":"sorted_full_trainable_names","weight_decay":"0x0.0p+0"},"protoco'
            b'l":"t9cpu-config-profile2048-v1","rng_roles":{"explicit_generators":[],"glob'
            b'al_streams":["python","numpy","torch_cpu"],"schedule":[0,0,0],"selection":{"'
            b'generator_state":null,"mode":"fixed_indexed","rng_role":"none","seed_consume'
            b'd":false,"shuffle":false}},"scheduler":{"gamma":"0x1.999999999999ap-1","kind'
            b'":"StepLR","last_epoch_constructor":-1,"step_size":1},"schema_version":3,"se'
            b'eds":{"data_seed_configured_unused":20261202,"model":20261130,"training":202'
            b'61201},"tokenizer":{"alphabet_codepoints":[9,10,13,32,33,34,35,36,37,38,39,4'
            b"0,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65"
            b",66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,"
            b"91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,1"
            b'12,113,114,115,116,117,118,119,120,121,122,123,124,125,126],"automatic_BOS_E'
            b'OS":false,"clean_up_tokenization_spaces":false,"completion_padding_side":"ri'
            b'ght","decode_skip_special_tokens":true,"decoder":"Fuse","first_character_id"'
            b':3,"kind":"ascii-wordlevel-v1","normalizer":null,"postprocessor":null,"promp'
            b't_padding_side":"left","special_tokens":{"EOS":{"id":1,"text":"<eos>"},"PAD"'
            b':{"id":0,"text":"<pad>"},"UNK":{"id":2,"text":"<unk>"}},"split_behavior":"is'
            b'olated","split_pattern":"[\\\\s\\\\S]","vocab_size":101}}'
        ),
        "cd7a5c0d4b66d45dc4261d603b3845cceecd871755630e98e07bd6e88abb6bbb",
    ),
    (
        "sampled",
        2,
        (
            b'{"B":8,"K":2,"grpo":{"B":8,"B_max":8,"G":4,"K":2,"asynchronous_rollouts":fal'
            b'se,"beta":"0x1.47ae147ae147bp-5","beta_loss_controls":["0x0.0p+0","0x1.47ae1'
            b'47ae147bp-5"],"epsilon":"0x1.999999999999ap-3","generation_batch_size":8,"ge'
            b'neration_call_overrides":{"disable_compile":true},"generation_config":{"_fro'
            b'm_model_config":false,"assistant_confidence_threshold":"0x1.999999999999ap-2'
            b'","assistant_early_exit":null,"assistant_lookbehind":10,"bad_words_ids":null'
            b',"begin_suppress_tokens":null,"bos_token_id":null,"cache_config":null,"cache'
            b'_implementation":"dynamic","constraints":null,"decoder_start_token_id":null,'
            b'"disable_compile":false,"diversity_penalty":"0x0.0p+0","do_sample":true,"dol'
            b'a_layers":null,"early_stopping":false,"encoder_no_repeat_ngram_size":0,"enco'
            b'der_repetition_penalty":"0x1.0000000000000p+0","eos_token_id":1,"epsilon_cut'
            b'off":"0x0.0p+0","eta_cutoff":"0x0.0p+0","exponential_decay_length_penalty":n'
            b'ull,"force_words_ids":null,"forced_bos_token_id":null,"forced_eos_token_id":'
            b'null,"guidance_scale":null,"is_assistant":false,"length_penalty":"0x1.000000'
            b'0000000p+0","low_memory":null,"max_length":20,"max_matching_ngram_size":null'
            b',"max_new_tokens":8,"max_time":null,"min_length":0,"min_new_tokens":0,"min_p'
            b'":null,"no_repeat_ngram_size":0,"num_assistant_tokens":20,"num_assistant_tok'
            b'ens_schedule":"constant","num_beam_groups":1,"num_beams":1,"num_return_seque'
            b'nces":1,"output_attentions":false,"output_hidden_states":false,"output_logit'
            b's":false,"output_scores":false,"pad_token_id":0,"penalty_alpha":null,"prefil'
            b'l_chunk_size":null,"prompt_lookup_num_tokens":null,"remove_invalid_values":f'
            b'alse,"renormalize_logits":false,"repetition_penalty":"0x1.0000000000000p+0",'
            b'"return_dict_in_generate":false,"return_legacy_cache":null,"sequence_bias":n'
            b'ull,"stop_strings":null,"suppress_tokens":null,"target_lookbehind":10,"tempe'
            b'rature":"0x1.0000000000000p+0","token_healing":false,"top_k":0,"top_p":"0x1.'
            b'0000000000000p+0","transformers_version":"4.57.6","typical_p":"0x1.000000000'
            b'0000p+0","use_cache":true,"watermarking_config":null},"gradient_accumulation'
            b'_steps":1,"importance_sampling_level":"token","loss_type":"grpo","mask_trunc'
            b'ated_completions":false,"max_completion_length":8,"max_grad_norm":"0x1.00000'
            b'00000000p+0","max_prompt_tokens":2048,"num_iterations":1,"per_device_train_b'
            b'atch_size":8,"processes":1,"sampled_completion_cap":8,"scale_rewards":"group'
            b'","scripted_completion_cap":256,"steps_per_generation":1,"temperature":"0x1.'
            b'0000000000000p+0","train_updates":3,"vllm":false},"kind":"t9cpu_config_v3","'
            b'lora":{"alpha":4,"bias":"none","dropout":"0x0.0p+0","init_lora_weights":true'
            b',"lora_bias":false,"modules_to_save":null,"r":2,"target_modules":["q_proj","'
            b'v_proj"],"task_type":"CAUSAL_LM","test_initial_B":"0x1.3333333333333p-3","us'
            b'e_dora":false,"use_rslora":false},"mode":"sampled","model":{"attention_bias"'
            b':false,"attention_dropout":"0x0.0p+0","attention_implementation":"eager","bo'
            b's_token_id":null,"eos_token_id":1,"head_dim":8,"hidden_act":"silu","hidden_s'
            b'ize":32,"initializer_range":"0x1.47ae147ae147bp-6","intermediate_size":64,"l'
            b'ayer_types":["full_attention"],"max_position_embeddings":4096,"max_window_la'
            b'yers":28,"num_attention_heads":4,"num_hidden_layers":1,"num_key_value_heads"'
            b':2,"pad_token_id":0,"rms_norm_eps":"0x1.0c6f7a0b5ed8dp-20","rope_scaling":nu'
            b'll,"rope_theta":"0x1.3880000000000p+13","sliding_window":4096,"tie_word_embe'
            b'ddings":true,"use_cache":true,"use_sliding_window":false,"vocab_size":101},"'
            b'optimizer":{"amsgrad":false,"betas":["0x1.ccccccccccccdp-1","0x1.ff7ced91687'
            b'2bp-1"],"capturable":false,"decoupled_weight_decay":true,"differentiable":fa'
            b'lse,"eps":"0x1.5798ee2308c3ap-27","foreach":false,"fused":false,"kind":"Adam'
            b'W","lr":"0x1.89374bc6a7efap-9","maximize":false,"parameter_groups":1,"parame'
            b'ter_order":"sorted_full_trainable_names","weight_decay":"0x0.0p+0"},"protoco'
            b'l":"t9cpu-config-profile2048-v1","rng_roles":{"explicit_generators":[],"glob'
            b'al_streams":["python","numpy","torch_cpu"],"schedule":[0,0,0],"selection":{"'
            b'generator_state":null,"mode":"fixed_indexed","rng_role":"none","seed_consume'
            b'd":false,"shuffle":false}},"scheduler":{"gamma":"0x1.999999999999ap-1","kind'
            b'":"StepLR","last_epoch_constructor":-1,"step_size":1},"schema_version":3,"se'
            b'eds":{"data_seed_configured_unused":20261202,"model":20261130,"training":202'
            b'61201},"tokenizer":{"alphabet_codepoints":[9,10,13,32,33,34,35,36,37,38,39,4'
            b"0,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65"
            b",66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,"
            b"91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,1"
            b'12,113,114,115,116,117,118,119,120,121,122,123,124,125,126],"automatic_BOS_E'
            b'OS":false,"clean_up_tokenization_spaces":false,"completion_padding_side":"ri'
            b'ght","decode_skip_special_tokens":true,"decoder":"Fuse","first_character_id"'
            b':3,"kind":"ascii-wordlevel-v1","normalizer":null,"postprocessor":null,"promp'
            b't_padding_side":"left","special_tokens":{"EOS":{"id":1,"text":"<eos>"},"PAD"'
            b':{"id":0,"text":"<pad>"},"UNK":{"id":2,"text":"<unk>"}},"split_behavior":"is'
            b'olated","split_pattern":"[\\\\s\\\\S]","vocab_size":101}}'
        ),
        "415c929d4cff7c2583c72c0cb15a255dd24fbe52a862c9d319d0678c2841e240",
    ),
)


def _variant(mode, K):
    require(type(mode) is str and mode in ("scripted", "sampled"), "Profile mode")
    integer(K, 1, 2)
    for expected_mode, expected_K, raw, expected_sha in _PROFILE_BLOBS:
        if mode == expected_mode and K == expected_K:
            require(
                sha(raw) == expected_sha and len(raw) <= CONFIG_BYTES, "Literal profile integrity"
            )
            return raw
    raise AssertionError("Unreachable finite profile")


def profile_bytes(mode, K):
    return _variant(mode, K)


def profile_sha256(mode, K):
    return sha(_variant(mode, K))


def tokenizer_sha256():
    return sha(canonical(json.loads(_variant("sampled", 1))["tokenizer"]))


def _pins(value):
    require(type(value) is tuple and 1 <= len(value) <= 32, "Pin tuple bound")
    result = []
    for item in value:
        require(type(item) is tuple and len(item) == 2, "Immutable pin pair")
        name, digest = item
        require(type(name) is str and 0 < len(name) <= 512 and name.isascii(), "Pin path")
        require(
            all(ch.isalnum() or ch in "._/-" for ch in name)
            and "\\" not in name
            and all(p not in ("", ".", "..") for p in name.split("/")),
            "Relative pin path",
        )
        hash_value(digest)
        result.append((name, digest))
    require(
        tuple(name for name, _ in result) == tuple(sorted({name for name, _ in result})),
        "Sorted unique pin names",
    )
    return tuple(result)


@dataclass(frozen=True, slots=True)
class FrozenProfile2048:
    protocol: str
    mode: str
    K: int
    source_pins: tuple[tuple[str, str], ...]
    runtime_pins: tuple[tuple[str, str], ...]

    def __post_init__(self):
        require(
            type(self.protocol) is str and self.protocol == "t9cpu-profile-context2048-v1",
            "Profile context version",
        )
        _variant(self.mode, self.K)
        _pins(self.source_pins)
        _pins(self.runtime_pins)


def owned_profile(context):
    require(type(context) is FrozenProfile2048, "Exact2048 profile context")
    return FrozenProfile2048(
        context.protocol,
        context.mode,
        context.K,
        _pins(context.source_pins),
        _pins(context.runtime_pins),
    )


def profile_context_sha256(context):
    owned = owned_profile(context)
    return sha(
        b"t9cpu-profile-context2048-v1\0"
        + canonical(
            dict(
                protocol=owned.protocol,
                mode=owned.mode,
                K=owned.K,
                source_sha256=dict(owned.source_pins),
                runtime_sha256=dict(owned.runtime_pins),
            )
        )
    )


def expected_config_bytes(context):
    owned = owned_profile(context)
    value = json.loads(_variant(owned.mode, owned.K))
    value.update(source_sha256=dict(owned.source_pins), runtime_sha256=dict(owned.runtime_pins))
    raw = canonical(value)
    require(len(raw) <= CONFIG_BYTES, "Config byte bound")
    return raw


@dataclass(frozen=True, slots=True)
class ValidatedConfig2048:
    protocol: str
    context: FrozenProfile2048
    context_sha256: str
    profile_sha256: str
    raw: bytes
    file_sha256: str
    runtime_compatibility_unassessed: bool = field(default=True, init=False)
    restore_authorized: bool = field(default=False, init=False)
    training_authorized: bool = field(default=False, init=False)
    G4_proof_verified: bool = field(default=False, init=False)


def validate_config_bytes2048(raw, expected_file_ref, context):
    require(type(raw) is bytes and 0 < len(raw) <= CONFIG_BYTES, "Config byte bound")
    require(type(expected_file_ref) is dict, "Config reference object")
    reference = expected_file_ref.copy()
    validate_ref(reference, limit=CONFIG_BYTES)
    require(file_ref(raw) == reference, "Config raw identity mismatch")
    owned = owned_profile(context)
    # Comparing exact expected canonical bytes rejects duplicate keys, types and
    # unknown fields without parsing any untrusted configuration or native class.
    require(raw == expected_config_bytes(owned), "Exact2048 config bytes required")
    return ValidatedConfig2048(
        "t9cpu-validated-config-bytes2048-v1",
        owned,
        profile_context_sha256(owned),
        profile_sha256(owned.mode, owned.K),
        raw,
        reference["sha256"],
    )
