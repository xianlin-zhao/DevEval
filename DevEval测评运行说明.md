# DevEval测评运行说明

## 一、数据准备

1. 将`/data/zxl/Search2026/Datasets/Source_Code.tar.gz`这个目录复制到自己的路径下，这是115个项目的源代码，解压
2. 完整的`data.jsonl`已经在本仓库下，`data_have_dependency_cross_file.jsonl`也在本仓库下，其中包括cross file dependency不为空的任务
3. 为了测评recall@k，还需要把`/data/zxl/Search2026/Datasets/Dependency_Data.tar.gz`复制到自己的路径下，解压



## 二、测评环境配置

根据README，新建conda环境

```bash
conda create --name DevEval --file environment.txt
conda activate DevEval
pip install -r requirement.txt
# replace the path with your own path
echo "export NLTK_DATA=/home/user/DevEval/nltk_data" >> ~/.bashrc
source ~/.bashrc
```

建议再额外安装nltk库，`pip install nltk` 还需安装必要的nltk包（但有可能某些test还是会失败，不过装了总比不装好）

在命令行里，`python`直接启动python环境，

```python
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')  # 可能下载比较慢
```



如果想测试一下环境配置是否正常，可以先把`pass_k.py`里面的`parser.add_argument('--output_file', type=Path, default=OUTPUT_FILE)` 默认值改为None，然后`python pass_k.py`

这其实是在用ground truth（也就是直接跑项目里原有的代码）来进行测评，按理说应该都通过。失败的任务会被保存在`failed_samples.json`里面，可能会失败300多个任务（别人也会遇到这样的情况）



## 三、测评pass@k

毕设暂定为只测评pass@1，也就是每个任务只让LLM生成一次代码，看测试用例通过率。pass@3，pass@5是指每个任务让LLM生成3次、5次代码，看看其中是否能有一次通过测试用例。

因此在`get_parser()`中，将n和k的默认值都设置为1

**每次**跑`pass_k.py`之前，需要将Source_Code重新解压一遍（因为DevEval的测评会污染数据集），可以写一个sh脚本，比如：（**记得把路径都改成自己的**）

`clean_deveval_zxl.sh`

```
rm -rf -- /data/zxl/Search2026/Datasets/Source_Code
tar -xzf /data/zxl/Search2026/Datasets/Source_Code.tar.gz -C /data/zxl/Search2026/Datasets
```

`sh clean_deveval_zxl.sh`

运行pass_k.py之前，需要修改代码里的4个路径：

* **SOURCE_CODE_ROOT**: Source_Code压缩包解压出来的文件夹
* **DATA_JSONL**: 本次要测评的任务文件，比如：如果是测评完整的所有115个项目，就用data.jsonl；如果只测评一个项目的生成代码，就用这个项目的filtered.jsonl；如果一次性测评多个项目的生成代码，就把这5个项目的filtered.jsonl用`CodeContextSearch/src/statistics/combine_projects_filtered.py`合成一个jsonl
* **OUTPUT_FILE**: LLM生成的代码，是跑完代码生成之后会生成一个jsonl文件，里面一定会有namespace字段和completion字段，表示对于某个任务LLM生成的代码（可以参考`/data/zxl/Search2026/outputData/devEvalCompletionOut/0303_small_cross_test/combined_no_context_completion.jsonl`）
* **LOG_FILE**: 跑完测评后会生成一个测评结果文件，jsonl格式（会包含Result字段，表示是否通过测试用例），改成自己希望保存的路径

改好后，`python pass_k.py`  运行完整的data.jsonl的测评约1.5小时

运行后，会在OUTPUT_FILE所在的文件夹下生成一个同名的csv文件，包含每个项目的pass@k，以及整体的pass@k



## 四、测评recall@k

**`parser/recall_k.py`**

因此在`get_parser()`中，将n和k的默认值都设置为1

运行recall_k.py之前，需要修改代码里的5个路径：

* **SOURCE_CODE_ROOT**: Source_Code压缩包解压出来的文件夹
* **DEPENDENCY_DATA_ROOT**: Dependency_Data压缩包解压出来的文件夹
* **DATA_JSONL**: 本次要测评的任务文件
* **OUTPUT_FILE**: LLM生成的代码
* **LOG_FILE**: 跑完测评后会生成一个测评结果文件，jsonl格式（会包含每个任务生成代码的recall情况），改成自己希望保存的路径

改好后，`python recall_k.py`  运行350个任务的测评大约15分钟

运行后，会在OUTPUT_FILE所在的文件夹下生成一个同名+_recall后缀的csv文件，包含每个项目的recall@k，以及整体的recall@k











































