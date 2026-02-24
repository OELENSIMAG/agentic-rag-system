from langchain_text_splitters import MarkdownHeaderTextSplitter
from core.splitter.splitter_interface import SplitterInterface


class MarkdownSplitterEngine(SplitterInterface):
    """
    Markdown splitter using LangChain's MarkdownHeaderTextSplitter.
    Splits markdown text into chunks based on header hierarchy (#, ##, ###).
    Each chunk retains its header metadata for context.
    """

    DEFAULT_HEADERS = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    def __init__(self, headers_to_split_on: list[tuple[str, str]] | None = None, strip_headers: bool = False):
        """
        Args:
            headers_to_split_on: List of (header_marker, header_name) tuples defining
                                 which markdown headers to split on.
                                 Defaults to H1, H2, H3.
            strip_headers: If True, removes the header line from chunk content.
        """
        self.headers_to_split_on = headers_to_split_on or self.DEFAULT_HEADERS
        self.strip_headers = strip_headers
        self._splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=self.strip_headers,
        )

    def split(self, text: str) -> list[dict]:
        """
        Split markdown text into chunks based on headers.

        Args:
            text: Raw markdown string.

        Returns:
            List of dicts with keys:
              - 'content': the chunk text
              - 'metadata': dict of header context (e.g. {'Header 1': '...', 'Header 2': '...'})
        """
        documents = self._splitter.split_text(text)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in documents
        ]

    def split_file(self, file_path: str) -> list[dict]:
        """
        Read a markdown file and split it into chunks.

        Args:
            file_path: Path to the markdown file.

        Returns:
            List of chunk dicts (same format as split()).
        """
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        return self.split(text)
