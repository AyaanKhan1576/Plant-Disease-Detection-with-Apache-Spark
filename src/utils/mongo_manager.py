"""
MongoDB connection and operations utility.

Provides:
- Connection management
- CRUD operations
- Bulk operations
- Error handling and retries
"""

from typing import Dict, List, Any, Optional
from pymongo import MongoClient, errors
from pymongo.collection import Collection
from pymongo.database import Database

from src.config.settings import Config
from src.utils.logger import get_logger


logger = get_logger("MongoDBManager")


class MongoDBManager:
    """Manages MongoDB connections and operations."""

    _client: Optional[MongoClient] = None
    _database: Optional[Database] = None

    @classmethod
    def connect(cls) -> Database:
        """
        Establish MongoDB connection.

        Returns:
            Database: MongoDB database instance.

        Raises:
            ConnectionError: If connection fails.
        """
        if cls._database is not None:
            return cls._database

        try:
            logger.info(f"Connecting to MongoDB: {Config.MONGO_URI}")

            cls._client = MongoClient(
                Config.MONGO_URI,
                connectTimeoutMS=Config.MONGO_CONNECTION_TIMEOUT,
                socketTimeoutMS=Config.MONGO_SOCKET_TIMEOUT,
                serverSelectionTimeoutMS=5000,
            )

            # Test connection
            cls._client.admin.command("ismaster")

            cls._database = cls._client[Config.MONGO_DB_NAME]

            logger.info(
                f"Connected to MongoDB database: {Config.MONGO_DB_NAME}"
            )

            return cls._database

        except errors.ConnectionFailure as e:
            logger.error(f"Failed to connect to MongoDB: {str(e)}")
            raise ConnectionError(f"MongoDB connection failed: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error during MongoDB connection: {str(e)}")
            raise

    @classmethod
    def get_collection(cls, collection_name: str) -> Collection:
        """
        Get a MongoDB collection.

        Args:
            collection_name (str): Name of the collection.

        Returns:
            Collection: MongoDB collection instance.
        """
        db = cls.connect()
        return db[collection_name]

    @classmethod
    def close(cls) -> None:
        """Close MongoDB connection."""
        if cls._client is not None:
            logger.info("Closing MongoDB connection")
            cls._client.close()
            cls._database = None
            cls._client = None

    @classmethod
    def insert_many(
        cls,
        collection_name: str,
        documents: List[Dict[str, Any]],
        ordered: bool = False,
    ) -> List[str]:
        """
        Insert multiple documents into a collection.

        Args:
            collection_name (str): Collection name.
            documents (List[Dict]): Documents to insert.
            ordered (bool): Whether to stop on first error.

        Returns:
            List[str]: Inserted document IDs.

        Raises:
            Exception: If insertion fails.
        """
        try:
            collection = cls.get_collection(collection_name)
            result = collection.insert_many(documents, ordered=ordered)
            logger.info(
                f"Inserted {len(result.inserted_ids)} documents into {collection_name}"
            )
            return result.inserted_ids

        except errors.DuplicateKeyError as e:
            logger.warning(f"Duplicate key error: {str(e)}")
            raise
        except Exception as e:
            logger.error(
                f"Error inserting documents into {collection_name}: {str(e)}"
            )
            raise

    @classmethod
    def insert_one(
        cls, collection_name: str, document: Dict[str, Any]
    ) -> str:
        """
        Insert a single document.

        Args:
            collection_name (str): Collection name.
            document (Dict): Document to insert.

        Returns:
            str: Inserted document ID.
        """
        collection = cls.get_collection(collection_name)
        result = collection.insert_one(document)
        return result.inserted_id

    @classmethod
    def find_many(
        cls,
        collection_name: str,
        query: Dict[str, Any] = None,
        projection: Dict[str, int] = None,
        limit: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Query multiple documents.

        Args:
            collection_name (str): Collection name.
            query (Dict): MongoDB query filter.
            projection (Dict): Fields to include/exclude.
            limit (int): Maximum documents to return (0 = no limit).

        Returns:
            List[Dict]: Query results.
        """
        collection = cls.get_collection(collection_name)
        query = query or {}
        cursor = collection.find(query, projection)

        if limit > 0:
            cursor = cursor.limit(limit)

        return list(cursor)

    @classmethod
    def find_one(
        cls,
        collection_name: str,
        query: Dict[str, Any],
        projection: Dict[str, int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Query a single document.

        Args:
            collection_name (str): Collection name.
            query (Dict): MongoDB query filter.
            projection (Dict): Fields to include/exclude.

        Returns:
            Dict or None: Document if found, None otherwise.
        """
        collection = cls.get_collection(collection_name)
        return collection.find_one(query, projection)

    @classmethod
    def count_documents(
        cls, collection_name: str, query: Dict[str, Any] = None
    ) -> int:
        """
        Count documents in a collection.

        Args:
            collection_name (str): Collection name.
            query (Dict): MongoDB query filter.

        Returns:
            int: Number of documents.
        """
        collection = cls.get_collection(collection_name)
        query = query or {}
        return collection.count_documents(query)

    @classmethod
    def delete_many(
        cls, collection_name: str, query: Dict[str, Any]
    ) -> int:
        """
        Delete multiple documents.

        Args:
            collection_name (str): Collection name.
            query (Dict): MongoDB query filter.

        Returns:
            int: Number of deleted documents.
        """
        collection = cls.get_collection(collection_name)
        result = collection.delete_many(query)
        logger.info(f"Deleted {result.deleted_count} documents from {collection_name}")
        return result.deleted_count

    @classmethod
    def create_index(
        cls, collection_name: str, field_name: str, unique: bool = False
    ) -> str:
        """
        Create an index on a collection.

        Args:
            collection_name (str): Collection name.
            field_name (str): Field to index.
            unique (bool): Whether index should be unique.

        Returns:
            str: Index name.
        """
        collection = cls.get_collection(collection_name)
        index_name = collection.create_index(field_name, unique=unique)
        logger.info(f"Created index '{index_name}' on {collection_name}.{field_name}")
        return index_name

    @classmethod
    def drop_collection(cls, collection_name: str) -> None:
        """
        Drop a collection.

        Args:
            collection_name (str): Collection name.
        """
        db = cls.connect()
        db.drop_collection(collection_name)
        logger.info(f"Dropped collection: {collection_name}")

    @classmethod
    def get_collection_stats(cls, collection_name: str) -> Dict[str, Any]:
        """
        Get statistics about a collection.

        Args:
            collection_name (str): Collection name.

        Returns:
            Dict: Collection statistics.
        """
        collection = cls.get_collection(collection_name)
        count = collection.count_documents({})
        return {
            "count": count,
            "indexes": len(collection.list_indexes()),
        }


if __name__ == "__main__":
    try:
        db = MongoDBManager.connect()
        logger.info(f"Connected to: {Config.MONGO_DB_NAME}")
        stats = MongoDBManager.get_collection_stats(Config.MONGO_COLLECTION_IMAGES)
        logger.info(f"Collection stats: {stats}")
    finally:
        MongoDBManager.close()
