"""Validate captured dry-run Python commands against both real parsers."""
from pathlib import Path
import sys
import itertools
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import context_study as study
import q1_extension as ext

def check(path):
    actual = Counter()
    for line in Path(path).read_text().splitlines():
        _, entry, *argv = line.split()
        assert entry in ('context_study.py','q1_extension.py')
        mod = study if entry == 'context_study.py' else ext
        args = mod.parse_args(argv)
        config = mod.config_for(args)
        assert config.num_workers == 4 and config.cv_dataset == args.dataset
        assert Path(args.runs) == Path('results_quality_v2')/('context' if mod==study else 'extension')
        assert config.train_data_path == ('data/alexandria' if args.dataset=='alexandria' else 'data/processed_train')
        actual[args.action,getattr(args,'experiment','proposed'),args.dataset,args.fold,args.seed]+=1
    models = ['proposed', *ext.EXPERIMENTS]
    datasets = ['alexandria','orchid']
    expected = Counter(itertools.product(['train','evaluate'],models,datasets,[1,2,3],[1,2,3]))
    expected.update(itertools.product(['report','benchmark'],models,datasets,[1],[1]))
    assert actual==expected, (actual-expected,expected-actual)
    print('Verified unique command grid:',Counter(k[0] for k in actual))

if __name__=='__main__':
    check(sys.argv[1])
