```shell
for item in  'hazelnut'  'transistor' 'toothbrush' 'capsule'  'zipper'   'cable'  'bottle'   'metal_nut' 'pill'  'screw' \
         ; do
cd get_foreground
python get_fg.py --dataset $item   --kernel-size 15 --gauss-sigma 15 \
 --local-layers layer2 --target-embed-dimension 512 --global-win 4 --global-pca 16
 cd ..
done
```