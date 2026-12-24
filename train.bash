output_dir="./output/"


# SMVP3D dataset
root_dir=''
list="snail david hedgehog dragon squirrel"
for i in $list; do
    time1=$(date "+%Y%m%d%H%M%S")
    python train.py \
        -s ${root_dir}${i} \
        -m ${output_dir}${i}_${time1}  \
        --resolution 1 \
        --iterations 15000 \
        --stokes_l 0.1 \
        --stokes_frame pj 
    python render.py \
    -m ${output_dir}${i}_${time1} \
    --resolution 1 \
    --img \
    --iteration -1 \
    --stokes_frame pj
done

# RMVP3D dataset
root_dir=''
list="shisa frog"
for i in $list; do
    time1=$(date "+%Y%m%d%H%M%S")
    python train.py \
        -s ${root_dir}${i} \
        -m ${output_dir}${i}_${time1}  \
        --resolution 2 \
        --iterations 15000 \
        --stokes_l 0.1 \
        --stokes_frame pj
    python render.py \
    -m ${output_dir}${i}_${time1} \
    --resolution 2 \
    --img \
    --iteration -1 \
    --stokes_frame pj
done

# PANDORA dataset
root_dir=''
list="owl vase"
for i in $list; do
    time1=$(date "+%Y%m%d%H%M%S")
    python train.py \
        -s ${root_dir}${i} \
        -m ${output_dir}${i}_${time1}  \
        --resolution 4 \
        --iterations 15000 \
        --stokes_l 0.1 \
        --stokes_frame pj

    python render.py \
    -m ${output_dir}${i}_${time1} \
    --resolution 4 \
    --img \
    --iteration -1 \
    --stokes_frame pj

done