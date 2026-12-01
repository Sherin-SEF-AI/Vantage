"""Round 20, I6: documents read for the design agent never inflate past a limit (vantage.core.docs_ingest).

A DOCX is a zip and a PDF's streams are deflated: a file under the 60 MB limit could unpack to gigabytes and take the
computer's memory. Each part now unpacks to at most MAX_INFLATED bytes; one that would go beyond is named, not read."""
import io
import zipfile

from vantage.core import docs_ingest as DI
from test_rig_designer import make_docx, make_pdf


def test_a_docx_whose_text_unpacks_beyond_the_limit_is_not_read(monkeypatch):
    monkeypatch.setattr(DI, 'MAX_INFLATED', 4000)
    small = DI.read('brief.docx', 'D1', make_docx(['The rig shall see 60 m ahead.']))
    assert small.sentences and not small.problems
    big = DI.read('big.docx', 'D1', make_docx(['The rig shall see 60 m ahead. ' * 300]))
    assert not big.sentences and 'over the' in big.problems[0] and 'limit' in big.problems[0]


def test_a_docx_that_states_a_false_size_is_cut_at_the_limit(monkeypatch):
    """The size in the zip's directory is the writer's word: the read itself stops at the limit."""
    monkeypatch.setattr(DI, 'MAX_INFLATED', 4000)
    data = bytearray(make_docx(['x ' * 5000]))
    with zipfile.ZipFile(io.BytesIO(bytes(data))) as z:
        info = z.getinfo('word/document.xml')
    real = info.file_size
    # claim a small size in the central directory entry (the local header is not what zipfile's getinfo reads)
    cd = data.rfind(b'PK\x01\x02')
    assert int.from_bytes(data[cd + 24:cd + 28], 'little') == real
    data[cd + 24:cd + 28] = (100).to_bytes(4, 'little')
    paras, problems = DI.docx_paragraphs(bytes(data))
    assert not paras and problems


def test_a_pdf_stream_that_unpacks_beyond_the_limit_is_named(monkeypatch):
    monkeypatch.setattr(DI, 'MAX_INFLATED', 4000)
    pdf = make_pdf([['The rig shall see 60 m ahead.'], ['A long page of text that goes on.'] * 300])
    paras, problems, pages = DI.pdf_paragraphs_builtin(pdf)
    assert pages == 2
    assert [t for p, t in paras if p == 1] == ['The rig shall see 60 m ahead.']
    assert not [t for p, t in paras if p == 2]
    assert any(p.startswith('Page 2: a content stream unpacks to more than') for p in problems), problems
