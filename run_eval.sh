# CUDA_VISIBLE_DEVICES=7 python ps_test.py \
#   -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   -p weights/groundingdino_swint_ogc.pth \
#   -t "purple shirt . black shorts . grey sneakers . black socks . purple t-shirt . grey shoes . a person" \
#   --dataset_root /root/workplace/dataset/prw \
#   -o outputs/prw_results-new-conf \
#   --save_vis



# CUDA_VISIBLE_DEVICES=7 python ps_test.py \
#   -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   -p weights/groundingdino_swint_ogc.pth \
#   -t "purple shirt . black shorts . grey sneakers . black socks . purple t-shirt . grey shoes . a person" \
#   --dataset_root /root/workplace/dataset/prw \
#   -o outputs/prw_results-batch \
#   --save_vis



# CUDA_VISIBLE_DEVICES=7 python ps_test.py \
#   -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   -p weights/groundingdino_swint_ogc.pth \
#   -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
#   --dataset_root /root/workplace/dataset/prw \
#   -o outputs/prw_results-gt-compare 
# #   --save_vis


# CUDA_VISIBLE_DEVICES=7 python ps_test.py \
#   -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   -p weights/groundingdino_swint_ogc.pth \
#   -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
#   --dataset_root /root/workplace/dataset/prw \
#   -o outputs/prw_results-all-gallery3 \
#   --save_vis




# CUDA_VISIBLE_DEVICES=7 python ps_test.py \
#   -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   -p weights/groundingdino_swint_ogc.pth \
#   -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
#   --dataset "CUHK-SYSU" \
#   --dataset_root /root/workplace/dataset/CUHK-SYSU \
#   -o outputs/cuhksysu/results-all-gallery1 \
#   --save_vis



CUDA_VISIBLE_DEVICES=0 python ps_test.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
  --dataset "PRW" \
  --dataset_root /root/workplace/dataset/prw \
  -o outputs/prw/swin-tiny-multi-prompt-thres-0.3-autocast-neptune-server \
  --box_threshold 0.3 
#   --save_vis
  
#   --batch_size 32 \


CUDA_VISIBLE_DEVICES=7 python ps_test.py \
  -c groundingdino/config/GroundingDINO_SwinB_cfg.py \
  -p weights/groundingdino_swinb_cogcoor.pth \
  -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
  --dataset "PRW" \
  --dataset_root /root/workplace/dataset/prw \
  -o outputs/prw/swin-base-multi-prompt-thres-0.4 \
  --box_threshold 0.4 \
  --save_vis


CUDA_VISIBLE_DEVICES=6 python ps_test.py \
  -c groundingdino/config/GroundingDINO_SwinB_cfg.py \
  -p weights/groundingdino_swinb_cogcoor.pth \
  -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
  --dataset "CUHK-SYSU" \
  --dataset_root /root/workplace/dataset/CUHK-SYSU \
  -o outputs/cuhksysu/swin-base-multi-prompt-thres-0.1 \
  --box_threshold 0.1 \
  --save_vis
  
#   -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \



CUDA_VISIBLE_DEVICES=0 python ps_test_batch.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  -t "white shirt . grey pants . grey shoes . pink sleeveless shirt . grey trousers . a person" \
  --dataset "PRW" \
  --dataset_root /root/workplace/dataset/prw \
  -o outputs/prw/swin-tiny-multi-prompt-thres-0.3-autocast-neptune-server \
  --batch_size 64 \
  --box_threshold 0.3 



  CUDA_VISIBLE_DEVICES=0 python ps_test_batch.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  -t "dummy" \
  --phrase_json /path/to/prw_tbps_phrases.json \
  --num_queries 500 \
  --dataset PRW \
  --dataset_root /root/workplace/dataset/prw \
  -o outputs/prw_500queries \
  --batch_size 8




CUDA_VISIBLE_DEVICES=1 python prw_eval.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  -t "dummy" \
  --phrase_json "prw_tbps_phrases.json" \
  --num_queries 3 \
  --dataset PRW \
  --dataset_root /root/workplace/dataset/prw \
  -o outputs/prw_3queries-exp2 \
  --batch_size 8




CUDA_VISIBLE_DEVICES=1 python cuhk_eval.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  --num_queries 3 \
  --dataset CUHK-SYSU \
  --dataset_root /root/workplace/dataset/CUHK-SYSU \
  -o outputs/cuhksysu_3queries-exp3 \
  --batch_size 8



  CUDA_VISIBLE_DEVICES=0 python ps_test_subset_query.py   -c groundingdino/config/GroundingDINO_SwinT_OGC.py   -p weights/groundingdino_swint_ogc.pth  -t "dummy" --phrase_json "prw_tbps_phrases.json" --num_queries 2100 --dataset PRW --dataset_root /root/workplace/dataset/prw -o outputs/prw_2100queries-600x900 --batch_size 8


  CUDA_VISIBLE_DEVICES=1 python ps_test_subset_query.py   -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth  -t "dummy" --phrase_json "cuhk_sysu_tbps_phrases.json" --num_queries 3 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o outputs/cuhksysu_3queries-600x900 --batch_size 8



CUDA_VISIBLE_DEVICES=1 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinB_cfg.py -p weights/groundingdino_swinb_cogcoor.pth --phrase_json "cuhk_sysu_tbps_phrases.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o outputs/cuhksysu-debug6-base-org-description --batch_size 8 --save_vis



CUDA_VISIBLE_DEVICES=1 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_sysu_tbps_phrases.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/ground-prompt-interval50-with-nms-phrase-bbox-vis --batch_size 8 --save_vis



CUDA_VISIBLE_DEVICES=7 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/claude-parsed-prompts-50 --batch_size 8 --save_vis



CUDA_VISIBLE_DEVICES=7 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm_sampled.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/claude-parsed-prompts-sampled100 --batch_size 8 --save_vis


CUDA_VISIBLE_DEVICES=7 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm-color-seperate100.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/cuhk_phrases_llm-color-seperate100-save1 --batch_size 8 --save_vis --save_phrase_crops


CUDA_VISIBLE_DEVICES=7 python cuhk_eval-with-clip.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm-color-seperate100.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/cuhk_phrases_llm-color-seperate100-save2 --batch_size 8 --save_vis --save_phrase_crops





CUDA_VISIBLE_DEVICES=6 python cuhk_eval-with-clip.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm-color-seperate100.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/cuhk_phrases_llm-color-seperate100-vit-L14-336 --batch_size 8 --save_vis --save_phrase_crops


CUDA_VISIBLE_DEVICES=5 python cuhk_eval-with-hsv.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm-color-seperate100.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/cuhk_phrases_llm-hsv-color-exp1- --batch_size 8 --save_vis --save_phrase_crops


CUDA_VISIBLE_DEVICES=6 python cuhk_eval.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm_sampled.json" --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/cuhk_phrase_org_prompt-600x900- --batch_size 8 #--save_vis --save_phrase_crops


CUDA_VISIBLE_DEVICES=6 python cuhk_eval-with-clip.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_phrases_llm-color-seperate100.json" --ori_phrase_json 'cuhk_phrases_llm_sampled.json' --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/ps-v10/ori-prompt-grounding-and-color-filter- --batch_size 8 --save_vis --save_phrase_crops




CUDA_VISIBLE_DEVICES=6 python cuhk_eval-with-clip.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_ollama100.json" --ori_phrase_json 'cuhk_phrases_llm_sampled.json' --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/ps-v10-ollama-based-json/ori-prompt-grounding-text-thres-0.4-color-filter --batch_size 8 --text_threshold 0.4 


CUDA_VISIBLE_DEVICES=8 python cuhk_eval-with-clip.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_ollama100.json" --ori_phrase_json 'cuhk_phrases_llm_sampled.json' --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/ps-v10-ollama-based-json/ori-prompt-grounding-text-thres-0.4-person-prompt-text-thres-0.25 --batch_size 8 --text_threshold 0.4 

#--save_vis --save_phrase_crops





CUDA_VISIBLE_DEVICES=8 python cuhk_eval-with-clip-ori.py -c groundingdino/config/GroundingDINO_SwinT_OGC.py -p weights/groundingdino_swint_ogc.pth --phrase_json "cuhk_ollama-gt-all2.json"  --num_queries 2900 --dataset CUHK-SYSU --dataset_root /root/workplace/dataset/CUHK-SYSU -o exps/cuhksysu-tiny/ps-v10-ollama-based-json/all-query/ori-prompt-grounding-color-filtering-clip-B32 --batch_size 8


