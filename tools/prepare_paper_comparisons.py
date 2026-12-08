"""Prepare comparison configs using the existing SUIM or DUT-USEG split."""
import argparse
import copy
import json
from pathlib import Path
from mmengine.config import Config

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'total_train/comparisons'
CONF=ROOT/'configs/paper_comparisons'
CK='checkpoints/comparisons/'
ITEMS=[
    ('hrnet_w18','HRNetV2-W18',60.71,'HRNet/HRNet-Semantic-Segmentation','SUIM-HRNetV2-W18'),
    ('hrnet_w32','HRNetV2-W32',62.09,'HRNet/HRNet-Semantic-Segmentation','SUIM-HRNetV2-W32'),
    ('suimnet_vgg','SUIMNet-VGG',61.12,'xahidbuffon/SUIM','SUIM-SUIMNet-VGG'),
    ('deeplabv3plus_r50','DeepLabV3+-R50',60.89,'tensorflow/models/tree/master/research/deeplab','SUIM-DeepLabV3plus-R50'),
    ('unet','U-Net',59.62,'','SUIM-UNet'),
    ('pspnet_r50','PSPNet-R50',56.20,'hszhao/PSPNet','SUIM-PSPNet-R50'),
    ('segformer_b0','SegFormer-B0',60.92,'NVlabs/SegFormer','SUIM-SegFormer-B0-Baseline'),
    ('segnet','SegNet-VGG16',61.60,'alexgkendall/caffe-segnet','SUIM-SegNet-VGG16'),
    ('san_vitb16','SAN-ViT-B16',61.15,'MendelXu/SAN','SUIM-SAN-ViT-B16'),
    ('uissnet','UISS-Net-R50',62.11,'Hezhiqian97/UISS-Net','SUIM-UISSNet-R50'),
    ('uwsegformer','UWSegFormer-B0',66.26,'SAWRJJ/UWSegFormer','SUIM-UWSegFormer-B0'),
]

def bn(value):
    if isinstance(value,dict):
        return {k: ('BN' if k=='type' and v=='SyncBN' else bn(v)) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(bn(v) for v in value)
    return value

def whole(kind, num_classes):
    pretrain={
        'suimnet_vgg':CK+'vgg16-397923af.pth',
        'segnet':CK+'vgg16-397923af.pth',
        'uissnet':CK+'resnet50-19c8e357.pth',
        'uwsegformer':'checkpoints/mit_b0_20220624-7e0fe6dd.pth',
    }.get(kind)
    return dict(type='EncoderDecoder',pretrained=None,
        data_preprocessor=dict(type='SegDataPreProcessor',mean=[123.675,116.28,103.53],
            std=[58.395,57.12,57.375],bgr_to_rgb=True,pad_val=0,seg_pad_val=255,size=(480,640)),
        backbone=dict(type='PaperWholeNetwork',kind=kind,num_classes=num_classes,pretrained=pretrain,with_cp=True),
        decode_head=dict(type='PaperLogitsHead',in_channels=num_classes,in_index=0,channels=num_classes,
            num_classes=num_classes,dropout_ratio=-1,align_corners=False,
            loss_decode=dict(type='CrossEntropyLoss',use_sigmoid=False,loss_weight=1.0)),
        train_cfg=dict(),test_cfg=dict(mode='whole'))

def model_for(tag, num_classes=8, vocabulary=None):
    if tag.startswith('hrnet_'):
        model=Config.fromfile(str(ROOT/'configs/_base_/models/fcn_hr18.py')).model.to_dict()
        width=int(tag.rsplit('w',1)[1])
        for stage in [2,3,4]:
            model['backbone']['extra'][f'stage{stage}']['num_channels']=tuple(width*2**i for i in range(stage))
        model['decode_head']['in_channels']=[width*2**i for i in range(4)]
        model['decode_head']['channels']=15*width
        model['pretrained']=CK+('hrnetv2_w18-00eb2006.pth' if width==18 else 'hrnetv2_w32-dc9eeb4f.pth')
    elif tag in ('deeplabv3plus_r50','pspnet_r50'):
        base='deeplabv3plus_r50-d8.py' if tag.startswith('deeplab') else 'pspnet_r50-d8.py'
        model=Config.fromfile(str(ROOT/'configs/_base_/models'/base)).model.to_dict()
        model['pretrained']=CK+'resnet50_v1c-2cccc1ad.pth'
    elif tag=='san_vitb16':
        model=Config.fromfile(str(ROOT/'configs/_base_/models/san_vit-b16.py')).model.to_dict()
        model['pretrained']=CK+'clip_vit-base-patch16-224_3rdparty-d08f8887.pth'
        model['text_encoder']['vocabulary']=vocabulary or ['background water','human diver','aquatic plants',
            'wrecks and ruins','underwater robot','reefs and invertebrates','fish and vertebrates','sea floor and rocks']
        model['data_preprocessor'].pop('size_divisor',None)
        model['data_preprocessor']['size_divisor']=32
        model['decode_head']['loss_decode'][0]['class_weight']=[1.0]*num_classes+[0.1]
    else:
        model=whole(tag, num_classes)
        if tag=='uwsegformer':
            model['decode_head']=dict(type='PaperUWMAAHead',in_channels=[32,64,160,256],
                in_index=[0,1,2,3],feature_strides=[4,8,16,32],channels=128,
                dropout_ratio=.1,norm_cfg=dict(type='BN',requires_grad=True),align_corners=False,
                loss_decode=dict(type='CrossEntropyLoss',use_sigmoid=False,loss_weight=1.0))
    model['decode_head']['num_classes']=num_classes
    if 'backbone' in model and model['backbone']['type']!='PaperWholeNetwork':
        model['data_preprocessor']['size']=(480,640)
    if model.get('auxiliary_head'):
        model['auxiliary_head']['num_classes']=num_classes
    if 'backbone' in model and model['backbone']['type'] in ('HRNet','ResNetV1c'):
        model['backbone']['with_cp']=True
    return bn(model)

def san_optimizer():
    return dict(type='OptimWrapper', optimizer=dict(type='AdamW', lr=0.0001,
        betas=(0.9, 0.999), weight_decay=0.0001), clip_grad=dict(max_norm=0.01, norm_type=2),
        paramwise_cfg=dict(custom_keys={'pos_embed': dict(decay_mult=0.), 'norm': dict(decay_mult=0.)}))


def source_url(repo):
    return ('https://github.com/' + repo if repo else
            'https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/')


def prepare_useg():
    """Create DUT-USEG configs and a review manifest outside the active queue."""
    baseline = Config.fromfile(str(ROOT / 'configs/local/baseline_useg_16val.py'))
    vocabulary = ['background water', 'sea cucumber', 'sea urchin', 'scallop', 'starfish']
    num_classes = baseline.model.decode_head.num_classes
    crop_size = baseline.crop_size
    jobs = []
    for tag, label, _, repo, sheet in ITEMS:
        if tag == 'segformer_b0':
            continue
        name = 'useg_compare_' + tag
        work_dir = './total_train/' + name
        directory = ROOT / work_dir
        if any((directory / file).exists() for file in ('process.json', 'validation_results.csv')):
            raise RuntimeError(f'Refusing to rewrite a started comparison: {name}')
        model = model_for(tag, num_classes, vocabulary)
        if tag in ('suimnet_vgg', 'uissnet'):

            model['data_preprocessor']['test_cfg'] = dict(size_divisor=32)
        elif tag == 'uwsegformer':


            model['data_preprocessor']['test_cfg'] = dict(size=crop_size)
            model['test_cfg'] = dict(mode='slide', crop_size=crop_size, stride=(320, 448))

        hooks = copy.deepcopy(baseline.custom_hooks)
        for hook in hooks:
            if hook['type'] == 'CheckpointHook':
                hook['out_dir'] = work_dir + '/recovery'
        config = dict(
            _base_='../local/baseline_useg_16val.py',
            model=dict(_delete_=True, **model),
            custom_imports=dict(imports=[*baseline.custom_imports.imports,
                                        'tools.my_tools.paper_comparison_models'],
                                allow_failed_imports=False),
            custom_hooks=hooks,
            work_dir=work_dir,
        )
        if tag == 'san_vitb16':
            config['optim_wrapper'] = dict(_delete_=True, **san_optimizer())
        relative = f'configs/paper_comparisons/{tag}_useg_160k.py'
        Config(config).dump(str(ROOT / relative))
        jobs.append(dict(name=name, model=label, config=relative, work_dir=work_dir,
                         title=f'DUT-USEG · {label} 对比实验结果',
                         sheetName=sheet.replace('SUIM-', 'DUT-USEG-', 1),
                         source=source_url(repo), sequence=len(jobs) + 1, status='prepared'))
    (OUT / 'useg_prepared_jobs.json').write_text(
        json.dumps(jobs, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Prepared {len(jobs)} DUT-USEG configs; existing Baseline and BSCNet are reused')


def prepare_suim():
    OUT.mkdir(parents=True,exist_ok=True)
    CONF.mkdir(parents=True,exist_ok=True)
    baseline=Config.fromfile(str(ROOT/'configs/local/baseline_suim_16val.py')).to_dict()
    jobs=[]
    inventory=[]
    for index,(tag,label,score,repo,sheet) in enumerate(ITEMS,1):
        name='suim_compare_'+tag
        source=source_url(repo)
        record=dict(model=label,paper_mIoU=score,source=source,open_code=True)
        if tag=='segformer_b0':
            record.update(status='existing_run_reused',work_dir='total_train/baseline_suim_16val',local_mIoU=67.07)
            inventory.append(record)
            continue
        config=copy.deepcopy(baseline)
        config['model']=model_for(tag)
        config['load_from']=None
        config['resume']=False
        config['work_dir']='./total_train/'+name
        config['custom_imports']['imports']+=['tools.my_tools.paper_comparison_models']
        config['custom_hooks']=[dict(type='ValidationHistoryHook'),dict(type='CheckpointHook',
            by_epoch=False,interval=500,filename_tmpl='recovery_iter_{}.pth',max_keep_ckpts=2,
            out_dir='./total_train/'+name+'/recovery',save_best=None,save_last=True,
            save_optimizer=True,save_param_scheduler=True)]
        if tag=='san_vitb16':

            config['optim_wrapper']=san_optimizer()
        relative='configs/paper_comparisons/'+tag+'_suim_160k.py'
        destination=ROOT/relative
        directory=ROOT/'total_train'/name
        if (directory/'process.json').exists():
            raise RuntimeError(f'Refusing to rewrite a started comparison: {name}')
        Config(config).dump(str(destination))
        job=dict(name=name,config=relative,title=f'SUIM · {label} 对比实验结果',sheetName=sheet,
            paper_mIoU=score,source=source,sequence=index,status='awaiting_validation')
        jobs.append(job)
        record.update(status='configured_pending_smoke',config=relative,work_dir='total_train/'+name)
        inventory.append(record)
    (OUT/'inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'prepared_jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Prepared {len(jobs)} new configs; reused completed SegFormer-B0 baseline')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('suim', 'useg'), default='suim')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CONF.mkdir(parents=True, exist_ok=True)
    if args.dataset == 'useg':
        prepare_useg()
    else:
        prepare_suim()


if __name__=='__main__':
    main()
