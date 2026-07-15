import type { Metadata } from "next";
import { ResearchWorkbench } from "./research-workbench";

export const metadata: Metadata = {
  title: "Research workbench",
};

export default function Home() {
  return <ResearchWorkbench />;
}

