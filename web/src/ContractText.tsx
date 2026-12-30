import { Fragment, type KeyboardEvent, memo } from "react";
import type { ShownParagraph, ShownPiece } from "./redline";

export interface PlaceInfo {
  title: string;
  sure: boolean;
}

interface TextProps {
  paragraphs: ShownParagraph[];
  places: Map<string, PlaceInfo>;
  selected: string | null;
  onPick: (place: string) => void;
}

/** The contract with its passages marked and with the accepted changes in it. */
export function ContractText({ paragraphs, places, selected, onPick }: TextProps) {
  let page: number | null = null;
  return (
    <div className="contract">
      {paragraphs.map((paragraph) => {
        const isNewPage = paragraph.page !== null && paragraph.page !== page;
        page = paragraph.page;
        const own = paragraph.pieces.some((piece) => piece.places.includes(selected ?? ""));
        return (
          <Fragment key={paragraph.key}>
            {isNewPage && <p className="page">Page {paragraph.page}</p>}
            <Paragraph
              paragraph={paragraph}
              places={places}
              selected={own ? selected : null}
              onPick={onPick}
            />
          </Fragment>
        );
      })}
    </div>
  );
}

interface ParagraphProps {
  paragraph: ShownParagraph;
  places: Map<string, PlaceInfo>;
  selected: string | null;
  onPick: (place: string) => void;
}

function looksTheSame(before: ParagraphProps, after: ParagraphProps): boolean {
  const pieces = after.paragraph.pieces;
  return (
    before.paragraph.pieces.length === pieces.length &&
    before.paragraph.pieces.every((piece, index) => {
      const next = pieces[index];
      return (
        piece.text === next?.text &&
        piece.kind === next.kind &&
        piece.places.join() === next.places.join() &&
        piece.places.every((id) => before.places.get(id)?.sure === after.places.get(id)?.sure)
      );
    })
  );
}

/** Words as the Word file shows them: struck, new, or as they were. */
function Words({ piece }: { piece: ShownPiece }) {
  if (piece.kind === "deleted") return <del>{piece.text}</del>;
  return piece.kind === "inserted" ? <ins>{piece.text}</ins> : piece.text;
}

const Paragraph = memo(
  function Paragraph({ paragraph, places, selected, onPick }: ParagraphProps) {
    let start = 0;
    return (
      <p className="paragraph" data-paragraph={paragraph.key}>
        <span className="label">{paragraph.label}</span>
        <span className="words">
          {paragraph.pieces.map((piece) => {
            const key = start;
            start += piece.text.length;
            if (piece.places.length === 0) return <Words key={key} piece={piece} />;
            const known = piece.places.map((place) => places.get(place));
            const isSelected = piece.places.includes(selected ?? "");
            const pick = () => {
              // where passages overlap, every click moves on to the next one
              const next = (piece.places.indexOf(selected ?? "") + 1) % piece.places.length;
              onPick(piece.places[next] ?? "");
            };
            return (
              // biome-ignore lint/a11y/useSemanticElements: a button cannot flow over several lines
              <span
                key={key}
                role="button"
                tabIndex={0}
                data-places={piece.places.join(" ")}
                className={known.some((place) => place?.sure) ? "mark" : "mark unsure"}
                aria-pressed={isSelected}
                title={known.map((place) => place?.title).join(", ")}
                onClick={pick}
                onKeyDown={(event: KeyboardEvent) => {
                  if (event.key !== "Enter" && event.key !== " ") return;
                  event.preventDefault();
                  pick();
                }}
              >
                <Words piece={piece} />
              </span>
            );
          })}
        </span>
      </p>
    );
  },
  // every poll brings new objects, and a long contract has thousands of paragraphs
  (before, after) =>
    before.selected === after.selected &&
    before.onPick === after.onPick &&
    looksTheSame(before, after),
);
