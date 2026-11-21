"""Pretrained weights.  scdissect never redistributes weights; this module fetches them from the official sources (or
links files you already have) and verifies the SHA-256 checksums of the exact versions used in the paper.

    scdissect download geneformer                      # Hugging Face ctheodoris/Geneformer (V2-316M)
    scdissect download scfoundation                    # Hugging Face genbio-ai/scFoundation (models.ckpt)
    scdissect download tgpt                            # Hugging Face lixiangchun/transcriptome-gpt-1024-8-16-64
    scdissect download nicheformer                     # Hugging Face theislab/Nicheformer + gene means (GitHub)
    scdissect download uce                             # Hugging Face minwoosun/uce-100m and minwoosun/uce-misc
    scdissect download scgpt --source DIR              # official whole-human checkpoint from the scGPT model zoo
                                                       # (Google Drive; download the folder first, then link it)
Set HF_ENDPOINT (e.g. https://hf-mirror.com) to use a Hugging Face mirror; files go to $SCDISSECT_WEIGHTS/<model>."""
import os
import shutil
from pathlib import Path

from ._utils import sha256
from .adapters.base import default_weights

SOURCES = {
    'geneformer': dict(repo='ctheodoris/Geneformer', files={
        'config.json': (['Geneformer-V2-316M/config.json', 'config.json'], '2cc4af3442644e84af71814a607b61c958d7b4e5ebde6791ab77b5f534ac6f6e'),
        'model.safetensors': (['Geneformer-V2-316M/model.safetensors', 'model.safetensors'],
                              '965ceccea81953d362081ef3843560a0e4fef88d396c28017881f1e94b1246f3'),
        'token_dictionary_gc104M.pkl': (['geneformer/token_dictionary_gc104M.pkl'], '67c445f4385127adfc48dcc072320cd65d6822829bf27dd38070e6e787bc597f'),
        'gene_median_dictionary_gc104M.pkl': (['geneformer/gene_median_dictionary_gc104M.pkl'], 'a51c53f6a771d64508dfaf61529df70e394c53bd20856926117ae5d641a24bf5'),
        'gene_name_id_dict_gc104M.pkl': (['geneformer/gene_name_id_dict_gc104M.pkl'], 'fabfa0c2f49c598c59ae432a32c3499a5908c033756c663b5e0cddf58deea8e1'),
        'ensembl_mapping_dict_gc104M.pkl': (['geneformer/ensembl_mapping_dict_gc104M.pkl'], '0819bcbd869cfa14279449b037eb9ed1d09a91310e77bd1a19d927465030e95c')}),
    'scfoundation': dict(repo='genbio-ai/scFoundation', files={
        'models.ckpt': (['models.ckpt'], '9f40bf324d3d0084c4b288d06f5af4fddd12206e2a3f022551d12e89e33a0ea9')}),
    'tgpt': dict(repo='lixiangchun/transcriptome-gpt-1024-8-16-64', files={
        'config.json': (['config.json'], '04650dd45007e825f9096502bb6221d1bff99b767b2f0372eba2041195ef62f6'),
        'pytorch_model.bin': (['pytorch_model.bin'], '9b9373ec77bd186fd9d38f09eb5361e8f5c181655b0e0b868fb879a16553f178'),
        'tokenizer.json': (['tokenizer.json'], '2bf03f8be6d2e83ba842c191c1851e1e23d319cd53ffcafb0095a74a40fefe25')}),
    'nicheformer': dict(repo='theislab/Nicheformer', files={
        'config.json': (['config.json'], 'f0e124908222eb2e7082be1ee141e5fea8c68c02fcb98c75c3118ee4b048c7b0'),
        'vocab.json': (['vocab.json'], '1ea4c02144cf02b669c5eb0419762f8acba9ac9da601e78ada90a390b3021a3e'),
        'model.safetensors': (['model.safetensors'], '65fff02ac9bdd978cbb06b158a60d94ec59a96f30e706aed2c56d213d582e603'),
        'dissociated_mean_script.npy': (
            ['https://raw.githubusercontent.com/theislab/nicheformer/main/data/model_means/dissociated_mean_script.npy'],
            '3fc2a444a415c05a299ce3664331dfb7e24016ab8cacb6c63dc5d78b85e260c1')}),
    'uce': dict(repo='minwoosun/uce-misc', files={
        'species_offsets.pkl': (['species_offsets.pkl'], 'abda5b2bc4018187e408623b292686a061912f449daceb4c9c9603caf0d62538'),
        'species_chrom.csv': (['species_chrom.csv'], 'a9e801829ffaf05b5d7e6c6ef12404326cf6796ad561ad62ce701884f07969f5'),
        'protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt': (
            ['protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt'],
            'a210e1cc7901513999b2bca3836ba9e2f203cd008be4e9a9d6412a2267de9748'),
        'uce-100m/config.json': (['config.json'], '063fb8ff4600cc258945e55fb312a2759b9908a024917b4eb338f99b937d3f75', 'minwoosun/uce-100m'),
        'uce-100m/pytorch_model.bin': (['pytorch_model.bin'], '7f6fc2b28dde083260988ef4a173a998b05d69d26a10137492b1525e4fd05660', 'minwoosun/uce-100m')}),
    'scgpt': dict(repo=None, url='https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo (whole-human)', files={
        'args.json': ([], 'c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60'),
        'best_model.pt': ([], '6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922'),
        'vocab.json': ([], 'acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f')}),
}


def verify(name, directory=None):
    """-> {file: True/False/None (missing)} against the paper's checksums"""
    d = Path(directory) if directory else default_weights(name)
    return {f: (sha256(d/f) == h if (d/f).exists() else None) for f, (_, h, *_) in SOURCES[name]['files'].items()}


def download(name, source=None, target=None, link=True):
    """fetch or link the weights of one model into target (default $SCDISSECT_WEIGHTS/<name>) and verify them"""
    spec = SOURCES[name]
    target = Path(target) if target else default_weights(name)
    target.mkdir(parents=True, exist_ok=True)
    for f, (remote, h, *repo) in spec['files'].items():
        dst = target/f
        dst.parent.mkdir(parents=True, exist_ok=True)
        repo = repo[0] if repo else spec['repo']
        if dst.exists() and sha256(dst) == h:
            continue
        if source is not None:
            src = Path(source)/f
            if not src.exists():
                raise FileNotFoundError(f'{src} not found')
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src.resolve(), dst) if link else shutil.copy2(src, dst)
        elif remote and remote[0].startswith('https://'):
            import urllib.request
            tmp = dst.with_suffix(dst.suffix+'.part')
            urllib.request.urlretrieve(remote[0], tmp)
            tmp.replace(dst)
        elif repo:
            from huggingface_hub import hf_hub_download
            last = None
            for r in remote:
                try:
                    p = hf_hub_download(repo, r)
                    break
                except Exception as e:                  # try the next known location of the file
                    last = e
            else:
                raise RuntimeError(f'could not download {f} from {repo}: {last}')
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(Path(p).resolve(), dst)
        else:
            raise RuntimeError(f'{name} weights must be downloaded manually from {spec["url"]}; then run '
                               f'scdissect download {name} --source <folder>')
        if sha256(dst) != h:
            raise RuntimeError(f'{dst} does not match the checksum of the version used in the paper')
    return verify(name, target)
