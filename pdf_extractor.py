"""
Baker's Transport Invoice OCR Pipeline

A production-quality OCR pipeline that extracts structured data from Baker's Transport
invoice PDFs. Converts PDF pages to images, performs OCR, detects document sections,
extracts invoice fields, parses item tables, and outputs structured JSON.

Author: Senior Python Engineer
Date: March 14, 2026
"""

import os
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, asdict, field

import numpy as np
import cv2
import pandas as pd
from pdf2image import convert_from_path
import pytesseract
from pytesseract import Output


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class InvoiceItem:
    """Represents a single line item from the invoice table."""
    part_number: Optional[str] = None
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering out None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class InvoiceTotals:
    """Represents the totals section of the invoice."""
    gross_amount: Optional[float] = None
    tax_amount: Optional[float] = None
    net_amount: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, filtering out None values."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class InvoiceData:
    """Represents the complete structured invoice data."""
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    driver_name: Optional[str] = None
    vehicle_info: Optional[str] = None
    load_number: Optional[str] = None
    customer_id: Optional[str] = None
    seal_number: Optional[str] = None
    items: List[InvoiceItem] = field(default_factory=list)
    totals: InvoiceTotals = field(default_factory=InvoiceTotals)
    raw_ocr_text: Optional[str] = None
    processing_timestamp: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with proper serialization."""
        return {
            'invoice_number': self.invoice_number,
            'invoice_date': self.invoice_date,
            'driver_name': self.driver_name,
            'vehicle_info': self.vehicle_info,
            'load_number': self.load_number,
            'customer_id': self.customer_id,
            'seal_number': self.seal_number,
            'items': [item.to_dict() for item in self.items],
            'totals': self.totals.to_dict(),
            'processing_timestamp': self.processing_timestamp
        }


class PDFProcessor:
    """Handles PDF to image conversion and preprocessing."""

    def __init__(self, pdf_path: str):
        """
        Initialize PDF processor.

        Args:
            pdf_path: Path to the PDF file.

        Raises:
            FileNotFoundError: If PDF file does not exist.
        """
        self.pdf_path = Path(pdf_path)
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        logger.info(f"Initialized PDFProcessor for {pdf_path}")

    def convert_to_images(self) -> List[np.ndarray]:
        """
        Convert PDF pages to images.

        Returns:
            List of numpy arrays representing PDF pages as images.
        """
        try:
            images = convert_from_path(str(self.pdf_path), dpi=300, poppler_path=r'C:/Program Files/Poppler/poppler/bin')
            images_np = [np.array(img) for img in images]
            logger.info(f"Converted {len(images_np)} PDF pages to images")
            return images_np
        except Exception as e:
            error_msg = str(e).lower()
            if 'poppler' in error_msg or 'pdfinfo' in error_msg:
                help_msg = (
                    "\nPoppler is not installed. Please install it using one of these methods:\n"
                    "\nWindows (via pip):\n"
                    "  pip install poppler-windows\n"
                    "\nWindows (via Chocolatey):\n"
                    "  choco install poppler\n"
                    "\nmacOS (via Homebrew):\n"
                    "  brew install poppler\n"
                    "\nLinux (Ubuntu/Debian):\n"
                    "  sudo apt-get install poppler-utils\n"
                    "\nLinux (RHEL/CentOS):\n"
                    "  sudo yum install poppler-utils"
                )
                logger.error(f"Failed to convert PDF to images: {e}{help_msg}")
                raise Exception(f"PDF conversion failed. Poppler is required but not installed.{help_msg}") from e
            else:
                logger.error(f"Failed to convert PDF to images: {e}")
                raise


class ImagePreprocessor:
    """Handles image preprocessing for improved OCR accuracy."""

    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for OCR: convert to grayscale, apply threshold.

        Args:
            image: Input image as numpy array (RGB).

        Returns:
            Preprocessed image as numpy array (grayscale).
        """
        # Convert BGR (from PDF) to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Apply adaptive thresholding for better text extraction
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )

        # Apply slight dilation and erosion to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)

        logger.debug("Image preprocessing completed")
        return processed


class OCRExtractor:
    """Handles OCR extraction using Tesseract."""

    @staticmethod
    def extract_text(image: np.ndarray) -> str:
        """
        Extract raw text from image using Tesseract OCR.

        Args:
            image: Preprocessed image as numpy array.

        Returns:
            Raw OCR text.
        """
        try:
            text = pytesseract.image_to_string(image)
            logger.debug(f"Extracted {len(text)} characters via OCR")
            return text
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return ""

    @staticmethod
    def extract_with_boxes(image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract text and bounding boxes from image.

        Args:
            image: Preprocessed image as numpy array.

        Returns:
            List of dictionaries with text and bounding box coordinates.
        """
        try:
            data = pytesseract.image_to_data(image, output_type=Output.DICT)
            results = []

            for i in range(len(data['text'])):
                if data['text'][i].strip():  # Skip empty entries
                    results.append({
                        'text': data['text'][i],
                        'x': data['left'][i],
                        'y': data['top'][i],
                        'width': data['width'][i],
                        'height': data['height'][i],
                        'confidence': data['confidence'][i]
                    })

            logger.debug(f"Extracted {len(results)} text boxes with coordinates")
            return results
        except Exception as e:
            logger.error(f"Bounding box extraction failed: {e}")
            return []


class DocumentAnalyzer:
    """Analyzes document structure and detects regions."""

    def __init__(self, text: str, boxes: List[Dict[str, Any]]):
        """
        Initialize document analyzer.

        Args:
            text: Raw OCR text from document.
            boxes: List of text boxes with coordinates.
        """
        self.text = text
        self.boxes = boxes
        self.lines = [line.strip() for line in text.split('\n') if line.strip()]

    def get_text_region(self, y_min: int, y_max: int) -> List[str]:
        """
        Extract text lines within a Y-coordinate range.

        Args:
            y_min: Minimum Y coordinate.
            y_max: Maximum Y coordinate.

        Returns:
            List of text lines in the region.
        """
        region_texts = []
        for box in self.boxes:
            if y_min <= box['y'] <= y_max:
                region_texts.append(box['text'])
        return region_texts

    def detect_table_region(self) -> Tuple[Optional[int], Optional[int]]:
        """
        Detect table region boundaries based on text patterns.

        Returns:
            Tuple of (y_min, y_max) coordinates or (None, None) if not found.
        """
        table_start = None
        table_end = None

        # Look for table indicators (Part, Description, Amount headers, etc.)
        for i, line in enumerate(self.lines):
            lower_line = line.lower()
            if any(keyword in lower_line for keyword in ['part', 'description', 'qty', 'price', 'amount']):
                if table_start is None:
                    table_start = i
                table_end = i

        if table_start is not None:
            # Estimate Y coordinates from box positions
            if self.boxes:
                avg_height = np.mean([box['height'] for box in self.boxes]) if self.boxes else 20
                table_start_y = max(0, self.boxes[0]['y'] if self.boxes else 0)
                table_end_y = min(9999, len(self.lines) * avg_height)
                logger.info(f"Detected table region: lines {table_start}-{table_end}")
                return (table_start_y, table_end_y)

        logger.warning("Could not detect table region")
        return (None, None)


class FieldExtractor:
    """Extracts specific fields from invoice text."""

    def __init__(self, text: str, boxes: List[Dict[str, Any]]):
        """
        Initialize field extractor.

        Args:
            text: Raw OCR text.
            boxes: List of text boxes with coordinates.
        """
        self.text = text
        self.boxes = boxes
        self.lines = [line.strip() for line in text.split('\n') if line.strip()]

    def extract_invoice_number(self) -> Optional[str]:
        """
        Extract invoice number from document.

        Returns:
            Invoice number or None.
        """
        for line in self.lines[:20]:  # Search in first 20 lines
            match = re.search(r'(?:invoice|inv|invoice\s*#|inv\s*#)[:\s]*([A-Z0-9\-]+)', line, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    def extract_invoice_date(self) -> Optional[str]:
        """
        Extract invoice date from document.

        Returns:
            Invoice date (formatted) or None.
        """
        date_patterns = [
            r'(?:date|dated)[:\s]*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})',
            r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})',
            r'(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[:\s]*\d{1,2}[,\s]*\d{4}'
        ]

        for line in self.lines[:30]:
            for pattern in date_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    return match.group(1).strip()
        return None

    def extract_driver_name(self) -> Optional[str]:
        """
        Extract driver name from document.

        Returns:
            Driver name or None.
        """
        for line in self.lines[:40]:
            match = re.search(r'(?:driver|operator)[:\s]*([A-Za-z\s]+)', line, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    def extract_vehicle_info(self) -> Optional[str]:
        """
        Extract vehicle information from document.

        Returns:
            Vehicle info or None.
        """
        for line in self.lines[:40]:
            match = re.search(
                r'(?:vehicle|truck|ute|van|reg|registration|plate)[:\s]*([A-Z0-9\-\s]+)',
                line, re.IGNORECASE
            )
            if match:
                return match.group(1).strip()
        return None

    def extract_load_number(self) -> Optional[str]:
        """
        Extract load number from shipment section.

        Returns:
            Load number or None.
        """
        for line in self.lines:
            match = re.search(r'(?:load|load\s*#|load\s*number)[:\s]*([A-Z0-9\-]+)', line, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None

    def extract_customer_id(self) -> Optional[str]:
        """
        Extract customer ID from document.

        Returns:
            Customer ID or None.
        """
        for line in self.lines:
            match = re.search(
                r'(?:customer|customer\s*id|cust\s*id|customer\s*#)[:\s]*([A-Z0-9\-]+)',
                line, re.IGNORECASE
            )
            if match:
                return match.group(1).strip()
        return None

    def extract_seal_number(self) -> Optional[str]:
        """
        Extract seal number from document.

        Returns:
            Seal number or None.
        """
        for line in self.lines:
            match = re.search(r'(?:seal|seal\s*#|seal\s*no)[:\s]*([A-Z0-9\-]+)', line, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None


class TableParser:
    """Parses item tables from OCR text."""

    def __init__(self, text: str, boxes: List[Dict[str, Any]]):
        """
        Initialize table parser.

        Args:
            text: Raw OCR text.
            boxes: List of text boxes with coordinates.
        """
        self.text = text
        self.boxes = boxes
        self.lines = [line.strip() for line in text.split('\n') if line.strip()]

    def parse_items(self) -> List[InvoiceItem]:
        """
        Parse invoice items from table.

        Returns:
            List of InvoiceItem objects.
        """
        items = []

        # Detect table start by looking for headers
        table_start_idx = None
        for i, line in enumerate(self.lines):
            if any(keyword in line.lower() for keyword in ['part', 'description', 'qty', 'amount']):
                table_start_idx = i + 1
                break

        if table_start_idx is None:
            logger.warning("Could not find table start marker")
            return items

        # Parse lines that look like data rows
        for i in range(table_start_idx, len(self.lines)):
            line = self.lines[i]

            # Skip lines that appear to be totals or section headers
            if any(keyword in line.lower() for keyword in ['total', 'subtotal', 'tax', 'net', 'gross']):
                break

            # Try to extract item fields using pattern matching
            item = self._parse_line(line)
            if item and (item.part_number or item.description):
                items.append(item)

        logger.info(f"Parsed {len(items)} invoice items")
        return items

    def _parse_line(self, line: str) -> Optional[InvoiceItem]:
        """
        Parse a single line into an InvoiceItem.

        Args:
            line: A line of text from the table.

        Returns:
            InvoiceItem or None if parsing fails.
        """
        # Split on multiple spaces to separate columns
        parts = re.split(r'\s{2,}', line)
        if len(parts) < 2:
            return None

        item = InvoiceItem()

        # First part is usually part number
        item.part_number = parts[0].strip() if parts[0].strip() else None

        # Second part is description
        item.description = parts[1].strip() if len(parts) > 1 else None

        # Extract numeric values (qty, price, amount)
        numbers = re.findall(r'\d+\.?\d*', line)
        if len(numbers) >= 1:
            try:
                item.quantity = float(numbers[0])
            except ValueError:
                pass

        if len(numbers) >= 2:
            try:
                item.unit_price = float(numbers[1])
            except ValueError:
                pass

        if len(numbers) >= 3:
            try:
                item.amount = float(numbers[-1])
            except ValueError:
                pass

        return item


class TotalsExtractor:
    """Extracts totals section from invoice."""

    def __init__(self, text: str):
        """
        Initialize totals extractor.

        Args:
            text: Raw OCR text.
        """
        self.text = text
        self.lines = [line.strip() for line in text.split('\n') if line.strip()]

    def extract_totals(self) -> InvoiceTotals:
        """
        Extract gross, tax, and net amounts from invoice.

        Returns:
            InvoiceTotals object.
        """
        totals = InvoiceTotals()

        for line in self.lines[-30:]:  # Search in last 30 lines
            lower_line = line.lower()

            # Extract gross amount
            if 'gross' in lower_line:
                amount = self._extract_amount(line)
                if amount:
                    totals.gross_amount = amount

            # Extract tax amount
            elif 'tax' in lower_line or 'gst' in lower_line:
                amount = self._extract_amount(line)
                if amount:
                    totals.tax_amount = amount

            # Extract net amount
            elif 'net' in lower_line or 'total' in lower_line:
                amount = self._extract_amount(line)
                if amount:
                    totals.net_amount = amount

        logger.info(f"Extracted totals: {totals}")
        return totals

    @staticmethod
    def _extract_amount(line: str) -> Optional[float]:
        """
        Extract numeric amount from line.

        Args:
            line: Text line containing amount.

        Returns:
            Float amount or None.
        """
        matches = re.findall(r'\$?\d+\.?\d*', line)
        if matches:
            try:
                # Get the last number (usually the amount at end of line)
                return float(matches[-1].replace('$', ''))
            except ValueError:
                return None
        return None


class DataNormalizer:
    """Normalizes extracted data."""

    @staticmethod
    def normalize_date(date_str: Optional[str]) -> Optional[str]:
        """
        Normalize date string to ISO format (YYYY-MM-DD).

        Args:
            date_str: Date string in various formats.

        Returns:
            Normalized date in ISO format or None.
        """
        if not date_str:
            return None

        # Try common date formats
        formats = [
            '%d/%m/%Y', '%d-%m-%Y', '%m/%d/%Y', '%m-%d-%Y',
            '%Y/%m/%d', '%Y-%m-%d', '%d/%m/%y', '%d-%m-%y',
            '%B %d, %Y', '%b %d, %Y'
        ]

        for fmt in formats:
            try:
                parsed = datetime.strptime(date_str.strip(), fmt)
                return parsed.strftime('%Y-%m-%d')
            except ValueError:
                continue

        logger.warning(f"Could not normalize date: {date_str}")
        return date_str

    @staticmethod
    def normalize_numeric(value: Optional[float]) -> Optional[float]:
        """
        Normalize numeric values.

        Args:
            value: Numeric value.

        Returns:
            Rounded to 2 decimal places or None.
        """
        if value is None:
            return None
        try:
            return round(float(value), 2)
        except (ValueError, TypeError):
            logger.warning(f"Could not normalize numeric value: {value}")
            return None

    @staticmethod
    def clean_text(text: Optional[str]) -> Optional[str]:
        """
        Clean and normalize text.

        Args:
            text: Raw text string.

        Returns:
            Cleaned text or None.
        """
        if not text:
            return None
        # Remove extra whitespace and control characters
        cleaned = re.sub(r'\s+', ' ', text.strip())
        return cleaned if cleaned else None


class ValidationRules:
    """Validates extracted invoice data."""

    @staticmethod
    def validate_invoice_data(invoice: InvoiceData) -> Dict[str, List[str]]:
        """
        Validate invoice data and return list of missing or invalid fields.

        Args:
            invoice: InvoiceData object to validate.

        Returns:
            Dictionary with validation results.
        """
        errors = []
        warnings = []

        # Required field validations
        if not invoice.invoice_number:
            errors.append("Missing invoice number")
        if not invoice.invoice_date:
            errors.append("Missing invoice date")

        # Recommended field validations
        if not invoice.driver_name:
            warnings.append("Missing driver name")
        if not invoice.vehicle_info:
            warnings.append("Missing vehicle information")

        # Data consistency checks
        if not invoice.items:
            warnings.append("No items found in table")
        else:
            for i, item in enumerate(invoice.items):
                if not item.part_number and not item.description:
                    warnings.append(f"Item {i+1}: Missing part number and description")

        # Numeric validation
        if invoice.totals.gross_amount is not None:
            if invoice.totals.gross_amount < 0:
                errors.append("Gross amount is negative")

        if invoice.totals.net_amount is not None and invoice.totals.gross_amount is not None:
            if invoice.totals.net_amount > invoice.totals.gross_amount:
                warnings.append("Net amount exceeds gross amount")

        validation = {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings
        }

        logger.info(f"Validation result: {validation}")
        return validation


class InvoiceProcessor:
    """Main processor that orchestrates the entire pipeline."""

    def __init__(self, pdf_path: str):
        """
        Initialize invoice processor.

        Args:
            pdf_path: Path to PDF file.
        """
        self.pdf_path = pdf_path
        self.images = None
        self.invoice_data = None

    def process(self) -> InvoiceData:
        """
        Process PDF and extract invoice data.

        Returns:
            InvoiceData object with extracted information.

        Raises:
            Exception: If critical processing steps fail.
        """
        try:
            logger.info(f"Starting invoice processing for {self.pdf_path}")

            # Step 1: Convert PDF to images
            pdf_processor = PDFProcessor(self.pdf_path)
            self.images = pdf_processor.convert_to_images()

            if not self.images:
                raise Exception("No images generated from PDF")

            # Process first page (assuming single-page invoices)
            image = self.images[0]
            logger.info(f"Processing first page of {len(self.images)} pages")

            # Step 2: Preprocess image
            preprocessor = ImagePreprocessor()
            processed_image = preprocessor.preprocess(image)

            # Step 3: Extract OCR data
            ocr_extractor = OCRExtractor()
            raw_text = ocr_extractor.extract_text(processed_image)
            boxes = ocr_extractor.extract_with_boxes(processed_image)

            if not raw_text:
                logger.warning("No text extracted via OCR")
                raw_text = ""

            # Step 4: Initialize invoice data object
            self.invoice_data = InvoiceData(raw_ocr_text=raw_text)
            self.invoice_data.processing_timestamp = datetime.now().isoformat()

            # Step 5: Extract header fields
            field_extractor = FieldExtractor(raw_text, boxes)
            self.invoice_data.invoice_number = field_extractor.extract_invoice_number()
            self.invoice_data.invoice_date = DataNormalizer.normalize_date(
                field_extractor.extract_invoice_date()
            )
            self.invoice_data.driver_name = DataNormalizer.clean_text(
                field_extractor.extract_driver_name()
            )
            self.invoice_data.vehicle_info = DataNormalizer.clean_text(
                field_extractor.extract_vehicle_info()
            )

            # Step 6: Extract shipment fields
            self.invoice_data.load_number = field_extractor.extract_load_number()
            self.invoice_data.customer_id = field_extractor.extract_customer_id()
            self.invoice_data.seal_number = field_extractor.extract_seal_number()

            # Step 7: Parse items table
            table_parser = TableParser(raw_text, boxes)
            self.invoice_data.items = table_parser.parse_items()

            # Step 8: Extract totals
            totals_extractor = TotalsExtractor(raw_text)
            totals = totals_extractor.extract_totals()
            self.invoice_data.totals.gross_amount = DataNormalizer.normalize_numeric(
                totals.gross_amount
            )
            self.invoice_data.totals.tax_amount = DataNormalizer.normalize_numeric(
                totals.tax_amount
            )
            self.invoice_data.totals.net_amount = DataNormalizer.normalize_numeric(
                totals.net_amount
            )

            logger.info("Invoice processing completed successfully")
            return self.invoice_data

        except Exception as e:
            logger.error(f"Invoice processing failed: {e}", exc_info=True)
            raise

    def save_json(self, output_path: str) -> None:
        """
        Save extracted invoice data to JSON file.

        Args:
            output_path: Path where JSON file should be saved.

        Raises:
            ValueError: If no invoice data has been processed yet.
        """
        if self.invoice_data is None:
            raise ValueError("No invoice data to save. Run process() first.")

        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            data_dict = self.invoice_data.to_dict()

            with open(output_file, 'w') as f:
                json.dump(data_dict, f, indent=2)

            logger.info(f"Invoice data saved to {output_path}")

        except Exception as e:
            logger.error(f"Failed to save JSON: {e}")
            raise

    def validate(self) -> Dict[str, Any]:
        """
        Validate extracted invoice data.

        Returns:
            Validation results dictionary.

        Raises:
            ValueError: If no invoice data has been processed yet.
        """
        if self.invoice_data is None:
            raise ValueError("No invoice data to validate. Run process() first.")

        validation = ValidationRules.validate_invoice_data(self.invoice_data)
        return validation


def main():
    """
    Main entry point for the invoice processing pipeline.

    Example usage:
        python pdf_extractor.py <pdf_path> <output_json_path>
    """
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pdf_extractor.py <pdf_path> [output_json_path]")
        sys.exit(1)

    pdf_path = sys.argv[1]
    output_json = sys.argv[2] if len(sys.argv) > 2 else "invoice_output.json"

    try:
        processor = InvoiceProcessor(pdf_path)
        invoice_data = processor.process()

        # Display validation results
        validation = processor.validate()
        logger.info(f"Validation: {validation}")

        if not validation['is_valid']:
            for error in validation['errors']:
                logger.error(f"  - {error}")

        for warning in validation['warnings']:
            logger.warning(f"  - {warning}")

        # Save to JSON
        processor.save_json(output_json)

        print(f"Processing completed. Output saved to {output_json}")
        print(f"Validation Status: {'PASSED' if validation['is_valid'] else 'FAILED'}")

    except Exception as e:
        logger.error(f"Processing failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
