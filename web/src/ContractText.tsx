import { Fragment, type KeyboardEvent, memo } from "react";
import type { ReviewParagraph } from "./types";

export interface PlaceInfo {
  title: string;
  sure: boolean;
}

interface TextProps {
  paragraphs: ReviewParagraph[];
  places: Map<string, PlaceInfo>;
  selected: string | null;
  onPick: (place: string) => void;
}

/** The contract with its passages marked. The server cut the text, so nothing is counted here. */
export function ContractText({ paragraphs, places, selected, onPick }: TextProps) {
  let page: number | null = null;
  let start = 0;
  return (
    <div className="contract">
      {paragraphs.map((paragraph) => {
        const isNewPage = paragraph.page !== null && paragraph.page !== page;
        page = paragraph.page;
        // a paragraph never moves, so the place of its first character is its name
        const key = start;
        start += paragraph.pieces.reduce((sum, piece) => sum + piece.text.length, 1);
        const own = paragraph.pieces.some((piece) => piece.places.includes(selected ?? ""));
        return (
          <Fragment key={key}>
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
  paragraph: ReviewParagraph;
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
        piece.places.join() === next.places.join() &&
        piece.places.every((id) => before.places.get(id)?.sure === after.places.get(id)?.sure)
      );
    })
  );
}

const Paragraph = memo(
  function Paragraph({ paragraph, places, selected, onPick }: ParagraphProps) {
    let start = 0;
    return (
      <p className="paragraph">
        <span className="label">{paragraph.label}</span>
        <span className="words">
          {paragraph.pieces.map((piece) => {
            const key = start;
            start += piece.text.length;
            if (piece.places.length === 0) return <Fragment key={key}>{piece.text}</Fragment>;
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
                {piece.text}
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
