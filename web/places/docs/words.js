// Every word of the reader for the documents. The documents themselves are files of the program (docs/).
export const W = {
  title: 'Documentation', search: 'Search the documentation', page: 'On this page', next: 'Next', before: 'Before', found: 'Results', results: n => n === 1 ? '1 place' : `${n} places`, nothing: 'Not found.', more: n => `${n} more`,
  notHere: 'This document is not here', missing: file => `The file docs/${file} is missing. It belongs to the program: an update, or the package itself, brings it back.`, start: 'All documents', again: 'Try again',
};
