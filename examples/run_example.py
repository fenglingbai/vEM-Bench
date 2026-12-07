"""A self-contained synthetic example. No experimental baseline data are used."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import zarr
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'evaluation'),str(ROOT/'evaluation/metrics')]
import evaluate as evaluator

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if a.output_dir.exists():p.error('Choose a new output directory')
    a.output_dir.mkdir(parents=True)
    truth=np.zeros((4,8,8),dtype=np.uint8);truth[1:3,2:6,2:6]=1
    zarr.save(str(a.output_dir/'prediction.zarr'),truth)
    task={'task_id':'synthetic_example','ground_truth':{'reference_path':'synthetic'},'evaluation':{'verification_method':'binary_dice','metrics':['dice','iou']},'public_contract':{'format':'zarr_label_volume','array_axes':['z','y','x'],'required_shape':[4,8,8],'prediction_path_field':'prediction_path','value_schema':{'dtype_family':'integer','allowed_values':[0,1]}}}
    sys.path.insert(0,str(ROOT/'evaluation/validation'))
    from contract_lib import load_registry,validate_submission_contract
    submission={'task_id':'synthetic_example','prediction_path':'prediction.zarr'}
    findings=validate_submission_contract({'task_id':task['task_id'],'submission':task['public_contract']},submission,load_registry(),a.output_dir,True,'full')
    assert not [f for f in findings if f.severity=='error'],findings
    (a.output_dir/'submission.json').write_text(json.dumps(submission,indent=2)+'\n')
    from verify_binary_segmentation import score_pair
    result=score_pair(truth,zarr.open(str(a.output_dir/'prediction.zarr'),mode='r')[:])
    assert result['dice']==1
    (a.output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'example':'synthetic_binary_segmentation','dice':result['dice'],'output_dir':str(a.output_dir)}))
if __name__=='__main__':main()
