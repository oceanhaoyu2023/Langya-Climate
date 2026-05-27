# train_config.py
# 程序所在的文件夹
code_root_path = "/public/home/wanghaoyu/Climate-Langya_v26.04/"


# 用于预测的数据的文件夹，这里就是GODAS数据集使用的是输入12的数据集
predict_dataset_path = "/public/home/wanghaoyu/三维变量处理_GODAS/滑动处理_in12/"

 
p1_save_path = code_root_path + 'generate_data_fit2/P1fit_real_predict/' 
p2_save_path = code_root_path + 'generate_data_fit2/P2fit_real_predict/'
p3_save_path = code_root_path + 'generate_data_fit2/P3fit_real_predict/'
# p1_save_path = code_root_path + 'data/P1fit_real_predict/' 
# p2_save_path = code_root_path + 'data/P2fit_real_predict/'
# p3_save_path = code_root_path + 'data/P3fit_real_predict/'


p1_state_dict_file = code_root_path + 'models/weights/model_u-tnt_p1sp_tmp[17073].pth'
p2_state_dict_file = code_root_path + 'models/weights/model_u-tnt_p2sp_tmp[17073].pth'
p3_state_dict_file = code_root_path + 'models/weights/model_swin-moe_p3sp_tmp[17073].pth'

