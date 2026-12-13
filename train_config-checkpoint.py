# train_config.py
# 程序所在的文件夹
code_root_path = "/public/home/wanghaoyu/Climate-Langya_v26.04/"


# 训练数据的文件夹，这里就是CMIP6数据集
train_dataset_path = "/public/home/wanghaoyu/三维变量处理_CMIP/滑动处理/"

# 用于微调的数据的文件夹，这里就是GODAS数据集使用的是输入12输出24的数据集
finetune_dataset_path = "/public/home/wanghaoyu/三维变量处理_GODAS/滑动处理_in12_out24/"
# finetune_dataset_path = "/public/home/wanghaoyu/三维变量处理_GODAS/滑动处理_in12/"



# faiss生成的向量存储在这里这是Faiss创建RAG使用的。
faiss_index_storge_path = code_root_path + "faiss_index_storage/" 
# RAG文件的索引路径这里RAG使用的就是CMIP，因此索引文件夹就是CMIP的
rag_search_path = train_dataset_path


# 利用第一阶段和第二阶段的模型生成一部分数据，用以第三阶段。
# 两个文件夹就是利用模型预测的结果
p1_generated_train_dataset_path = code_root_path + "/public/home/wanghaoyu/Predicted-Data-P1_Climate-LangYa/"
p2_generated_train_dataset_path = code_root_path + "/public/home/wanghaoyu/Predicted-Data-P2_Climate-LangYa/"

# 用以微调数据集中前半部分，即微调训练集的预测
p1_generated_finetune_dataset_path = code_root_path + 'generate_data_fit2/P1fit/' 
p2_generated_finetune_dataset_path = code_root_path + 'generate_data_fit2/P2fit/'
p3_generated_finetune_dataset_path = code_root_path + 'generate_data_fit2/P3fit/'



# 为了不被随意覆盖，保存的weights不会直接覆盖state_dict_file而是以加后缀tmp[job_id]的形式保存
# 训练完成后，需要手动修改训练好的模型权重名称
# use_amp有些程序写了半精度单精度的两种代码，有的只有一种。
train_config_p1 = dict(
    learning_rate = 1e-7,
    epochs = 100,
    use_amp = True,

    state_dict_file = code_root_path + 'models/weights/model_u-tnt_p1.pth',
    
    dataloader_kwargs = dict(
        batch_size=2,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    ),
) 
train_config_p1sp = dict(
    learning_rate = 1e-6,
    epochs = 300,
    use_amp = True,

    state_dict_file = code_root_path + 'models/weights/model_u-tnt_p1sp_tmp[17073].pth',
    
    dataloader_kwargs = dict(
        batch_size=2,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    ),
) 



train_rag_config = dict(
    # RAG分为AutoEncoder模型推理得到特征向量，和后续利用特征向量进行Faiss索引两部分，这两部分都需要gpu。
    # 为了节省资源，指定相同的gpu
    faiss_device_index = 3, # RAG中Faiss数据库使用的gpu
    rag_device = 'cuda:3', # RAG中计算特征向量模型使用的gpu
    
    learning_rate = 1e-5,
    epochs = 1000,
    use_amp = True, # 这里没有处理use_amp=False的代码

    state_dict_file = code_root_path + 'models/weights/model_autoencoder_rag.pth',
    
    dataloader_kwargs = dict(
        batch_size=16,
        num_workers=2,
        pin_memory=True,
        drop_last=True # drop_last=True最好使用。暂不确定drop_last=False会导致什么结果，可能部分代码报错。下均同
    ),

    faiss_file = code_root_path + 'train/rag_faiss_autoencoder/faiss_index.bin',
    db_name = code_root_path + "train/rag_faiss_autoencoder/input_target.db"
) 




train_config_p2 = dict(
    learning_rate = 1e-6,
    epochs = 100,
    use_amp = True, # p2没有处理use_amp=False的代码

    state_dict_file = code_root_path + 'models/weights/model_u-tnt_p2.pth',
    
    dataloader_kwargs = dict(
        batch_size=2,
        num_workers=0, # 这里不确定num_workers是否可行。由于RAG查询是以服务的形式进行的，num_workers!=0可能潜在与RAG查询冲突。num_workers=0速度并不慢，足够用。下num_workers=0同
        pin_memory=False,
        drop_last=True
    ),
)
train_config_p2sp = dict(
    learning_rate = 1e-6,
    epochs = 300,
    use_amp = True,

    state_dict_file = code_root_path + 'models/weights/model_u-tnt_p2sp_tmp[17073].pth',
    
    dataloader_kwargs = dict(
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        drop_last=True
    ),
) 




train_config_p3 = dict(
    learning_rate = 5e-5,
    epochs = 100,

    state_dict_file = code_root_path + 'models/weights/model_swin-moe_p3.pth',
    
    dataloader_kwargs = dict(
        batch_size=8,
        num_workers=2,
        pin_memory=True,
        drop_last=True
    ),
)
train_config_p3sp = dict(
    learning_rate = 1e-5,
    epochs = 300,

    state_dict_file = code_root_path + 'models/weights/model_swin-moe_p3sp.pth',
    
    dataloader_kwargs = dict(
        batch_size=1,
        num_workers=1,
        pin_memory=True,
        drop_last=True
    ),
)